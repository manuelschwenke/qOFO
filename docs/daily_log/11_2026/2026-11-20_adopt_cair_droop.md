# 2026-11-20 – Adopted interface for the Case-2 reruns: joint box + interface droop; S2 reads common endpoints

Branch `res/adopt-cair-droop-2026-11-20` from dcadbff. Handover:
`experiments/ch_11_case2_multisystem/mc/HANDOVER_adopt_cair_droop.md` (copy on Z:\Python_Projekte).

## Decision (author, 2026-11-20 evening)

- Interface droop adopted (settings of campaign 0009).
- Joint box adopted for the TS-OFO declaration (OFO+).
- SVR+ uses the common endpoints instead of the joint box (option b).
- Zonotope not adopted. Arguments: the TS step problem stays unchanged (box bounds per virtual actuator), and the
  joint box tracked better in R2/R3 (`2026-11-20_zono_cair.md` on branch res/zono-cair-2026-11-20).

## What was changed

| File | Change | Reason |
|---|---|---|
| `controller/dso_controller.py` | `generate_capability_message` computes the common endpoints: S·(q_max − q) and S·(q_min − q), all converters at one bound. Per interface the lower and the higher are sent as `q_common_min/max_mvar`. Calls whose per-interface minima are not one of the two vectors are counted (`_cair_common_mixed_count`). | Under the joint box, S2 would otherwise read the shrunk box. Its line between neutral point and endpoint is realisable without it. |
| `core/message.py` | `CapabilityMessage` carries optional `q_common_min_mvar`, `q_common_max_mvar` (default None). | Transport. |
| `controller/svr_controller.py` | `SVRZoneController.receive_capability` reads the common endpoints when sent, else q_min/q_max as before. | S2 uses the common part. |
| `experiments/runners/multi_tso_dso.py` | The shunt feed-forward offset shifts the common endpoints as it shifts q_min/q_max. | S2 reads the message after the shift. |
| `tests/test_svr_common_endpoints.py` | 4 tests: equal to the interval form with one-signed columns, message default, S2 reads the endpoints, fallback. | |
| `docs/daily_log/11_2026/2026-11-20_adopt_smoke.py` | 45-min R2 smoke for one variant, optional regression against a log. | |

With one-signed columns (all R2 states checked), the common endpoints equal the interval form. Under `interval`
nothing changes for any variant. The TS-OFO ignores the new fields.

## Smoke (laptop, R2 = E2, first 45 min)

Script `docs/daily_log/11_2026/2026-11-20_adopt_smoke.py`, 135 records each. Outputs are on the laptop in
`C:\Users\Manuel Schwenke\qOFO_runs\adopt_smoke_20261120\`.

| Run | Result |
|---|---|
| S2, `interval`, no droop, against the R2 run of record (`_r2_dip27/0005_..._dip27/S2/log.pkl`) | Max coupler-flow difference 9.3e-10 Mvar. S2 reads the common endpoints, and they equal the interval form. No mixed-sign call. |
| S2, ADOPT (joint box + droop) | Runs (214 s). No joint-box fallback, no mixed-sign call. Droop active: effective summed setpoints at 45 min DSO_1 −33.8, DSO_2 −37.7, DSO_3 −18.5, DSO_4 −111.2 Mvar. |
| O3, ADOPT | Runs (108 s). No fallback, no mixed-sign call. |

Not checked: S2 with ADOPT over the full horizon, and its effect on the S2 metrics. These come from the overnight
runs.
