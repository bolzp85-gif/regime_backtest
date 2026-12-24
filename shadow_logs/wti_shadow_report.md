# WTI Shadow Holdout Evaluation

Generated UTC: `2026-12-24T03:45:43.254398+00:00`

Stage: **COLLECTING**

Frozen model: `WTI_MODEL_D_FROZEN_2026-09-02_v1`

Eligible observations: **72**

## Matured outcomes

- 5D: 69
- 20D: 56
- 60D: 17

## Horizon metrics

| Horizon | Current IC | Model D IC | Δ D−Current | Current Direction | Model D Direction | D Signals | Bootstrap P(Δ>0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5D | -0.060 | -0.061 | -0.001 | 55.9% | 63.9% | 36 | n/a |
| 20D | +0.020 | +0.067 | +0.047 | 66.7% | 69.6% | 23 | n/a |
| 60D | -0.564 | -0.554 | +0.010 | 0.0% | 0.0% | 6 | n/a |

## Risk-state metrics

- Current Stress AUC 20D: 0.405
- Model D Stress AUC 20D: 0.413

## Pre-registered evaluation gate

- ✅ Freeze integrity: expected Model-D version only: `WTI_MODEL_D_FROZEN_2026-09-02_v1`
- ❌ Source-health OK rate >= 95%: `88.9%`
- ✅ Model D 20D IC > Current 20D IC: `D +0.067 vs Current +0.020`
- ✅ Model D absolute 20D IC > 0: `+0.067`
- ✅ Model D Direction 20D >= 50% with at least 20 extreme signals: `69.6%; signals=23`
- ❌ Model D Stress AUC >= 0.55 and >= Current with adequate event/non-event counts: `D 0.413 vs Current 0.405; events=25, non-events=31`

## Verdict: **NO_DECISION_COLLECTING**

No model decision is allowed yet. The holdout is still collecting matured 20D outcomes.
