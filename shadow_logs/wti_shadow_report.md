# WTI Shadow Holdout Evaluation

Generated UTC: `2026-12-23T03:42:36.464365+00:00`

Stage: **COLLECTING**

Frozen model: `WTI_MODEL_D_FROZEN_2026-09-02_v1`

Eligible observations: **72**

## Matured outcomes

- 5D: 68
- 20D: 55
- 60D: 16

## Horizon metrics

| Horizon | Current IC | Model D IC | Δ D−Current | Current Direction | Model D Direction | D Signals | Bootstrap P(Δ>0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5D | -0.034 | -0.034 | -0.000 | 57.6% | 65.7% | 35 | n/a |
| 20D | +0.039 | +0.087 | +0.048 | 65.0% | 68.2% | 22 | n/a |
| 60D | -0.556 | -0.544 | +0.012 | 0.0% | 0.0% | 6 | n/a |

## Risk-state metrics

- Current Stress AUC 20D: 0.419
- Model D Stress AUC 20D: 0.427

## Pre-registered evaluation gate

- ✅ Freeze integrity: expected Model-D version only: `WTI_MODEL_D_FROZEN_2026-09-02_v1`
- ❌ Source-health OK rate >= 95%: `90.0%`
- ✅ Model D 20D IC > Current 20D IC: `D +0.087 vs Current +0.039`
- ✅ Model D absolute 20D IC > 0: `+0.087`
- ✅ Model D Direction 20D >= 50% with at least 20 extreme signals: `68.2%; signals=22`
- ❌ Model D Stress AUC >= 0.55 and >= Current with adequate event/non-event counts: `D 0.427 vs Current 0.419; events=25, non-events=30`

## Verdict: **NO_DECISION_COLLECTING**

No model decision is allowed yet. The holdout is still collecting matured 20D outcomes.
