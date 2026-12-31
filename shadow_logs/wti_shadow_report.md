# WTI Shadow Holdout Evaluation

Generated UTC: `2026-12-31T03:55:56.298290+00:00`

Stage: **EARLY_READ**

Frozen model: `WTI_MODEL_D_FROZEN_2026-09-02_v1`

Eligible observations: **72**

## Matured outcomes

- 5D: 70
- 20D: 60
- 60D: 21

## Horizon metrics

| Horizon | Current IC | Model D IC | Δ D−Current | Current Direction | Model D Direction | D Signals | Bootstrap P(Δ>0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5D | -0.065 | -0.067 | -0.002 | 57.1% | 64.9% | 37 | n/a |
| 20D | +0.002 | +0.046 | +0.044 | 72.0% | 74.1% | 27 | n/a |
| 60D | -0.478 | -0.465 | +0.013 | 0.0% | 0.0% | 6 | n/a |

## Risk-state metrics

- Current Stress AUC 20D: 0.388
- Model D Stress AUC 20D: 0.397

## Pre-registered evaluation gate

- ✅ Freeze integrity: expected Model-D version only: `WTI_MODEL_D_FROZEN_2026-09-02_v1`
- ❌ Source-health OK rate >= 95%: `84.7%`
- ✅ Model D 20D IC > Current 20D IC: `D +0.046 vs Current +0.002`
- ✅ Model D absolute 20D IC > 0: `+0.046`
- ✅ Model D Direction 20D >= 50% with at least 20 extreme signals: `74.1%; signals=27`
- ❌ Model D Stress AUC >= 0.55 and >= Current with adequate event/non-event counts: `D 0.397 vs Current 0.388; events=26, non-events=34`

## Verdict: **NO_DECISION_EARLY_READ**

Early descriptive read only. No production decision is allowed at this stage.
