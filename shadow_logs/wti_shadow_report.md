# WTI Shadow Holdout Evaluation

Generated UTC: `2026-12-18T02:49:20.510216+00:00`

Stage: **COLLECTING**

Frozen model: `WTI_MODEL_D_FROZEN_2026-09-02_v1`

Eligible observations: **72**

## Matured outcomes

- 5D: 65
- 20D: 52
- 60D: 13

## Horizon metrics

| Horizon | Current IC | Model D IC | Δ D−Current | Current Direction | Model D Direction | D Signals | Bootstrap P(Δ>0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5D | +0.066 | +0.067 | +0.001 | 63.3% | 71.9% | 32 | n/a |
| 20D | +0.101 | +0.152 | +0.052 | 64.7% | 68.4% | 19 | n/a |
| 60D | -0.566 | -0.555 | +0.011 | 0.0% | 0.0% | 6 | n/a |

## Risk-state metrics

- Current Stress AUC 20D: 0.465
- Model D Stress AUC 20D: 0.474

## Pre-registered evaluation gate

- ✅ Freeze integrity: expected Model-D version only: `WTI_MODEL_D_FROZEN_2026-09-02_v1`
- ❌ Source-health OK rate >= 95%: `93.5%`
- ✅ Model D 20D IC > Current 20D IC: `D +0.152 vs Current +0.101`
- ✅ Model D absolute 20D IC > 0: `+0.152`
- ❌ Model D Direction 20D >= 50% with at least 20 extreme signals: `68.4%; signals=19`
- ❌ Model D Stress AUC >= 0.55 and >= Current with adequate event/non-event counts: `D 0.474 vs Current 0.465; events=25, non-events=27`

## Verdict: **NO_DECISION_COLLECTING**

No model decision is allowed yet. The holdout is still collecting matured 20D outcomes.
