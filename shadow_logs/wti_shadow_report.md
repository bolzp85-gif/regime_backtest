# WTI Shadow Holdout Evaluation

Generated UTC: `2026-12-04T11:42:21.388979+00:00`

Stage: **COLLECTING**

Frozen model: `WTI_MODEL_D_FROZEN_2026-09-02_v1`

Eligible observations: **65**

## Matured outcomes

- 5D: 58
- 20D: 43
- 60D: 5

## Horizon metrics

| Horizon | Current IC | Model D IC | Δ D−Current | Current Direction | Model D Direction | D Signals | Bootstrap P(Δ>0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5D | +0.011 | -0.006 | -0.017 | 56.5% | 68.0% | 25 | n/a |
| 20D | +0.011 | +0.081 | +0.070 | 40.0% | 40.0% | 10 | n/a |
| 60D | n/a | n/a | n/a | 0.0% | 0.0% | 2 | n/a |

## Risk-state metrics

- Current Stress AUC 20D: 0.417
- Model D Stress AUC 20D: 0.433

## Pre-registered evaluation gate

- ✅ Freeze integrity: expected Model-D version only: `WTI_MODEL_D_FROZEN_2026-09-02_v1`
- ✅ Source-health OK rate >= 95%: `95.6%`
- ✅ Model D 20D IC > Current 20D IC: `D +0.081 vs Current +0.011`
- ✅ Model D absolute 20D IC > 0: `+0.081`
- ❌ Model D Direction 20D >= 50% with at least 20 extreme signals: `40.0%; signals=10`
- ❌ Model D Stress AUC >= 0.55 and >= Current with adequate event/non-event counts: `D 0.433 vs Current 0.417; events=20, non-events=23`

## Verdict: **NO_DECISION_COLLECTING**

No model decision is allowed yet. The holdout is still collecting matured 20D outcomes.
