# WTI Shadow Holdout Evaluation

Generated UTC: `2026-12-30T03:49:11.182720+00:00`

Stage: **COLLECTING**

Frozen model: `WTI_MODEL_D_FROZEN_2026-09-02_v1`

Eligible observations: **72**

## Matured outcomes

- 5D: 70
- 20D: 59
- 60D: 20

## Horizon metrics

| Horizon | Current IC | Model D IC | Δ D−Current | Current Direction | Model D Direction | D Signals | Bootstrap P(Δ>0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5D | -0.065 | -0.067 | -0.002 | 57.1% | 64.9% | 37 | n/a |
| 20D | -0.005 | +0.039 | +0.044 | 70.8% | 73.1% | 26 | n/a |
| 60D | -0.499 | -0.487 | +0.012 | 0.0% | 0.0% | 6 | n/a |

## Risk-state metrics

- Current Stress AUC 20D: 0.369
- Model D Stress AUC 20D: 0.376

## Pre-registered evaluation gate

- ✅ Freeze integrity: expected Model-D version only: `WTI_MODEL_D_FROZEN_2026-09-02_v1`
- ❌ Source-health OK rate >= 95%: `85.7%`
- ✅ Model D 20D IC > Current 20D IC: `D +0.039 vs Current -0.005`
- ✅ Model D absolute 20D IC > 0: `+0.039`
- ✅ Model D Direction 20D >= 50% with at least 20 extreme signals: `73.1%; signals=26`
- ❌ Model D Stress AUC >= 0.55 and >= Current with adequate event/non-event counts: `D 0.376 vs Current 0.369; events=25, non-events=34`

## Verdict: **NO_DECISION_COLLECTING**

No model decision is allowed yet. The holdout is still collecting matured 20D outcomes.
