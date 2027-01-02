# WTI Shadow Holdout Evaluation

Generated UTC: `2027-01-02T03:44:56.092576+00:00`

Stage: **EARLY_READ**

Frozen model: `WTI_MODEL_D_FROZEN_2026-09-02_v1`

Eligible observations: **72**

## Matured outcomes

- 5D: 70
- 20D: 61
- 60D: 22

## Horizon metrics

| Horizon | Current IC | Model D IC | Δ D−Current | Current Direction | Model D Direction | D Signals | Bootstrap P(Δ>0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5D | -0.065 | -0.067 | -0.002 | 57.1% | 64.9% | 37 | n/a |
| 20D | +0.011 | +0.056 | +0.045 | 73.1% | 75.0% | 28 | n/a |
| 60D | -0.465 | -0.457 | +0.008 | 0.0% | 0.0% | 6 | n/a |

## Risk-state metrics

- Current Stress AUC 20D: 0.403
- Model D Stress AUC 20D: 0.414

## Pre-registered evaluation gate

- ✅ Freeze integrity: expected Model-D version only: `WTI_MODEL_D_FROZEN_2026-09-02_v1`
- ❌ Source-health OK rate >= 95%: `83.7%`
- ✅ Model D 20D IC > Current 20D IC: `D +0.056 vs Current +0.011`
- ✅ Model D absolute 20D IC > 0: `+0.056`
- ✅ Model D Direction 20D >= 50% with at least 20 extreme signals: `75.0%; signals=28`
- ❌ Model D Stress AUC >= 0.55 and >= Current with adequate event/non-event counts: `D 0.414 vs Current 0.403; events=27, non-events=34`

## Verdict: **NO_DECISION_EARLY_READ**

Early descriptive read only. No production decision is allowed at this stage.
