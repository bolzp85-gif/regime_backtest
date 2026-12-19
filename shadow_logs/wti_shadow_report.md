# WTI Shadow Holdout Evaluation

Generated UTC: `2026-12-19T02:45:50.403335+00:00`

Stage: **COLLECTING**

Frozen model: `WTI_MODEL_D_FROZEN_2026-09-02_v1`

Eligible observations: **72**

## Matured outcomes

- 5D: 66
- 20D: 53
- 60D: 14

## Horizon metrics

| Horizon | Current IC | Model D IC | Δ D−Current | Current Direction | Model D Direction | D Signals | Bootstrap P(Δ>0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5D | +0.030 | +0.030 | +0.000 | 61.3% | 69.7% | 33 | n/a |
| 20D | +0.083 | +0.133 | +0.051 | 66.7% | 70.0% | 20 | n/a |
| 60D | -0.560 | -0.552 | +0.009 | 0.0% | 0.0% | 6 | n/a |

## Risk-state metrics

- Current Stress AUC 20D: 0.449
- Model D Stress AUC 20D: 0.457

## Pre-registered evaluation gate

- ✅ Freeze integrity: expected Model-D version only: `WTI_MODEL_D_FROZEN_2026-09-02_v1`
- ❌ Source-health OK rate >= 95%: `92.3%`
- ✅ Model D 20D IC > Current 20D IC: `D +0.133 vs Current +0.083`
- ✅ Model D absolute 20D IC > 0: `+0.133`
- ✅ Model D Direction 20D >= 50% with at least 20 extreme signals: `70.0%; signals=20`
- ❌ Model D Stress AUC >= 0.55 and >= Current with adequate event/non-event counts: `D 0.457 vs Current 0.449; events=25, non-events=28`

## Verdict: **NO_DECISION_COLLECTING**

No model decision is allowed yet. The holdout is still collecting matured 20D outcomes.
