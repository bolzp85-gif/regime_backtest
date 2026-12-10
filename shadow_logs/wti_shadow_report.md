# WTI Shadow Holdout Evaluation

Generated UTC: `2026-12-10T11:36:56.990105+00:00`

Stage: **COLLECTING**

Frozen model: `WTI_MODEL_D_FROZEN_2026-09-02_v1`

Eligible observations: **67**

## Matured outcomes

- 5D: 62
- 20D: 47
- 60D: 8

## Horizon metrics

| Horizon | Current IC | Model D IC | Δ D−Current | Current Direction | Model D Direction | D Signals | Bootstrap P(Δ>0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5D | +0.039 | +0.032 | -0.008 | 59.3% | 69.0% | 29 | n/a |
| 20D | +0.031 | +0.088 | +0.058 | 57.1% | 57.1% | 14 | n/a |
| 60D | n/a | n/a | n/a | 0.0% | 0.0% | 5 | n/a |

## Risk-state metrics

- Current Stress AUC 20D: 0.403
- Model D Stress AUC 20D: 0.408

## Pre-registered evaluation gate

- ✅ Freeze integrity: expected Model-D version only: `WTI_MODEL_D_FROZEN_2026-09-02_v1`
- ❌ Source-health OK rate >= 95%: `93.1%`
- ✅ Model D 20D IC > Current 20D IC: `D +0.088 vs Current +0.031`
- ✅ Model D absolute 20D IC > 0: `+0.088`
- ❌ Model D Direction 20D >= 50% with at least 20 extreme signals: `57.1%; signals=14`
- ❌ Model D Stress AUC >= 0.55 and >= Current with adequate event/non-event counts: `D 0.408 vs Current 0.403; events=21, non-events=26`

## Verdict: **NO_DECISION_COLLECTING**

No model decision is allowed yet. The holdout is still collecting matured 20D outcomes.
