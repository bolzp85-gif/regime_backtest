# WTI Shadow Holdout Evaluation

Generated UTC: `2026-12-22T04:25:24.547828+00:00`

Stage: **COLLECTING**

Frozen model: `WTI_MODEL_D_FROZEN_2026-09-02_v1`

Eligible observations: **72**

## Matured outcomes

- 5D: 67
- 20D: 54
- 60D: 15

## Horizon metrics

| Horizon | Current IC | Model D IC | Δ D−Current | Current Direction | Model D Direction | D Signals | Bootstrap P(Δ>0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5D | +0.003 | +0.002 | -0.000 | 59.4% | 67.6% | 34 | n/a |
| 20D | +0.069 | +0.119 | +0.049 | 68.4% | 71.4% | 21 | n/a |
| 60D | -0.550 | -0.539 | +0.011 | 0.0% | 0.0% | 6 | n/a |

## Risk-state metrics

- Current Stress AUC 20D: 0.433
- Model D Stress AUC 20D: 0.441

## Pre-registered evaluation gate

- ✅ Freeze integrity: expected Model-D version only: `WTI_MODEL_D_FROZEN_2026-09-02_v1`
- ❌ Source-health OK rate >= 95%: `91.1%`
- ✅ Model D 20D IC > Current 20D IC: `D +0.119 vs Current +0.069`
- ✅ Model D absolute 20D IC > 0: `+0.119`
- ✅ Model D Direction 20D >= 50% with at least 20 extreme signals: `71.4%; signals=21`
- ❌ Model D Stress AUC >= 0.55 and >= Current with adequate event/non-event counts: `D 0.441 vs Current 0.433; events=25, non-events=29`

## Verdict: **NO_DECISION_COLLECTING**

No model decision is allowed yet. The holdout is still collecting matured 20D outcomes.
