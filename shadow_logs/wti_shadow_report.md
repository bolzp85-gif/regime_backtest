# WTI Shadow Holdout Evaluation

Generated UTC: `2026-12-02T18:36:54.593561+00:00`

Stage: **COLLECTING**

Frozen model: `WTI_MODEL_D_FROZEN_2026-09-02_v1`

Eligible observations: **63**

## Matured outcomes

- 5D: 56
- 20D: 41
- 60D: 4

## Horizon metrics

| Horizon | Current IC | Model D IC | Δ D−Current | Current Direction | Model D Direction | D Signals | Bootstrap P(Δ>0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5D | +0.037 | +0.021 | -0.016 | 57.1% | 69.6% | 23 | n/a |
| 20D | -0.012 | +0.064 | +0.076 | 25.0% | 25.0% | 8 | n/a |
| 60D | n/a | n/a | n/a | 0.0% | 0.0% | 1 | n/a |

## Risk-state metrics

- Current Stress AUC 20D: 0.407
- Model D Stress AUC 20D: 0.423

## Pre-registered evaluation gate

- ✅ Freeze integrity: expected Model-D version only: `WTI_MODEL_D_FROZEN_2026-09-02_v1`
- ✅ Source-health OK rate >= 95%: `95.5%`
- ✅ Model D 20D IC > Current 20D IC: `D +0.064 vs Current -0.012`
- ✅ Model D absolute 20D IC > 0: `+0.064`
- ❌ Model D Direction 20D >= 50% with at least 20 extreme signals: `25.0%; signals=8`
- ❌ Model D Stress AUC >= 0.55 and >= Current with adequate event/non-event counts: `D 0.423 vs Current 0.407; events=19, non-events=22`

## Verdict: **NO_DECISION_COLLECTING**

No model decision is allowed yet. The holdout is still collecting matured 20D outcomes.
