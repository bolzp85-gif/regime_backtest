# WTI Shadow Holdout Evaluation

Generated UTC: `2026-12-09T08:02:03.923031+00:00`

Stage: **COLLECTING**

Frozen model: `WTI_MODEL_D_FROZEN_2026-09-02_v1`

Eligible observations: **66**

## Matured outcomes

- 5D: 61
- 20D: 46
- 60D: 8

## Horizon metrics

| Horizon | Current IC | Model D IC | Δ D−Current | Current Direction | Model D Direction | D Signals | Bootstrap P(Δ>0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5D | +0.027 | +0.016 | -0.011 | 57.7% | 67.9% | 28 | n/a |
| 20D | +0.030 | +0.091 | +0.061 | 53.8% | 53.8% | 13 | n/a |
| 60D | n/a | n/a | n/a | 0.0% | 0.0% | 5 | n/a |

## Risk-state metrics

- Current Stress AUC 20D: 0.415
- Model D Stress AUC 20D: 0.425

## Pre-registered evaluation gate

- ✅ Freeze integrity: expected Model-D version only: `WTI_MODEL_D_FROZEN_2026-09-02_v1`
- ❌ Source-health OK rate >= 95%: `93.0%`
- ✅ Model D 20D IC > Current 20D IC: `D +0.091 vs Current +0.030`
- ✅ Model D absolute 20D IC > 0: `+0.091`
- ❌ Model D Direction 20D >= 50% with at least 20 extreme signals: `53.8%; signals=13`
- ❌ Model D Stress AUC >= 0.55 and >= Current with adequate event/non-event counts: `D 0.425 vs Current 0.415; events=21, non-events=25`

## Verdict: **NO_DECISION_COLLECTING**

No model decision is allowed yet. The holdout is still collecting matured 20D outcomes.
