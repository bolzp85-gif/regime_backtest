# WTI Shadow Holdout Evaluation

Generated UTC: `2026-12-15T17:05:35.133361+00:00`

Stage: **COLLECTING**

Frozen model: `WTI_MODEL_D_FROZEN_2026-09-02_v1`

Eligible observations: **70**

## Matured outcomes

- 5D: 63
- 20D: 50
- 60D: 11

## Horizon metrics

| Horizon | Current IC | Model D IC | Δ D−Current | Current Direction | Model D Direction | D Signals | Bootstrap P(Δ>0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5D | +0.058 | +0.056 | -0.001 | 60.7% | 70.0% | 30 | n/a |
| 20D | +0.108 | +0.162 | +0.055 | 60.0% | 64.7% | 17 | n/a |
| 60D | -0.536 | -0.518 | +0.018 | 0.0% | 0.0% | 6 | n/a |

## Risk-state metrics

- Current Stress AUC 20D: 0.463
- Model D Stress AUC 20D: 0.471

## Pre-registered evaluation gate

- ✅ Freeze integrity: expected Model-D version only: `WTI_MODEL_D_FROZEN_2026-09-02_v1`
- ❌ Source-health OK rate >= 95%: `93.3%`
- ✅ Model D 20D IC > Current 20D IC: `D +0.162 vs Current +0.108`
- ✅ Model D absolute 20D IC > 0: `+0.162`
- ❌ Model D Direction 20D >= 50% with at least 20 extreme signals: `64.7%; signals=17`
- ❌ Model D Stress AUC >= 0.55 and >= Current with adequate event/non-event counts: `D 0.471 vs Current 0.463; events=24, non-events=26`

## Verdict: **NO_DECISION_COLLECTING**

No model decision is allowed yet. The holdout is still collecting matured 20D outcomes.
