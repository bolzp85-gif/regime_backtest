# WTI Shadow Holdout Evaluation

Generated UTC: `2026-12-03T22:22:06.092164+00:00`

Stage: **COLLECTING**

Frozen model: `WTI_MODEL_D_FROZEN_2026-09-02_v1`

Eligible observations: **64**

## Matured outcomes

- 5D: 57
- 20D: 42
- 60D: 4

## Horizon metrics

| Horizon | Current IC | Model D IC | Δ D−Current | Current Direction | Model D Direction | D Signals | Bootstrap P(Δ>0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5D | +0.017 | -0.000 | -0.017 | 54.5% | 66.7% | 24 | n/a |
| 20D | -0.009 | +0.064 | +0.074 | 33.3% | 33.3% | 9 | n/a |
| 60D | n/a | n/a | n/a | 0.0% | 0.0% | 1 | n/a |

## Risk-state metrics

- Current Stress AUC 20D: 0.389
- Model D Stress AUC 20D: 0.405

## Pre-registered evaluation gate

- ✅ Freeze integrity: expected Model-D version only: `WTI_MODEL_D_FROZEN_2026-09-02_v1`
- ✅ Source-health OK rate >= 95%: `95.5%`
- ✅ Model D 20D IC > Current 20D IC: `D +0.064 vs Current -0.009`
- ✅ Model D absolute 20D IC > 0: `+0.064`
- ❌ Model D Direction 20D >= 50% with at least 20 extreme signals: `33.3%; signals=9`
- ❌ Model D Stress AUC >= 0.55 and >= Current with adequate event/non-event counts: `D 0.405 vs Current 0.389; events=19, non-events=23`

## Verdict: **NO_DECISION_COLLECTING**

No model decision is allowed yet. The holdout is still collecting matured 20D outcomes.
