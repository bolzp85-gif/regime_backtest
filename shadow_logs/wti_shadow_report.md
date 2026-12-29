# WTI Shadow Holdout Evaluation

Generated UTC: `2026-12-29T05:01:50.070037+00:00`

Stage: **COLLECTING**

Frozen model: `WTI_MODEL_D_FROZEN_2026-09-02_v1`

Eligible observations: **72**

## Matured outcomes

- 5D: 70
- 20D: 58
- 60D: 19

## Horizon metrics

| Horizon | Current IC | Model D IC | Δ D−Current | Current Direction | Model D Direction | D Signals | Bootstrap P(Δ>0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5D | -0.065 | -0.067 | -0.002 | 57.1% | 64.9% | 37 | n/a |
| 20D | -0.003 | +0.042 | +0.045 | 69.6% | 72.0% | 25 | n/a |
| 60D | -0.533 | -0.521 | +0.012 | 0.0% | 0.0% | 6 | n/a |

## Risk-state metrics

- Current Stress AUC 20D: 0.381
- Model D Stress AUC 20D: 0.388

## Pre-registered evaluation gate

- ✅ Freeze integrity: expected Model-D version only: `WTI_MODEL_D_FROZEN_2026-09-02_v1`
- ❌ Source-health OK rate >= 95%: `86.7%`
- ✅ Model D 20D IC > Current 20D IC: `D +0.042 vs Current -0.003`
- ✅ Model D absolute 20D IC > 0: `+0.042`
- ✅ Model D Direction 20D >= 50% with at least 20 extreme signals: `72.0%; signals=25`
- ❌ Model D Stress AUC >= 0.55 and >= Current with adequate event/non-event counts: `D 0.388 vs Current 0.381; events=25, non-events=33`

## Verdict: **NO_DECISION_COLLECTING**

No model decision is allowed yet. The holdout is still collecting matured 20D outcomes.
