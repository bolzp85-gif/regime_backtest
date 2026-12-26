# WTI Shadow Holdout Evaluation

Generated UTC: `2026-12-26T03:27:27.188476+00:00`

Stage: **COLLECTING**

Frozen model: `WTI_MODEL_D_FROZEN_2026-09-02_v1`

Eligible observations: **72**

## Matured outcomes

- 5D: 70
- 20D: 57
- 60D: 18

## Horizon metrics

| Horizon | Current IC | Model D IC | Δ D−Current | Current Direction | Model D Direction | D Signals | Bootstrap P(Δ>0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5D | -0.065 | -0.067 | -0.002 | 57.1% | 64.9% | 37 | n/a |
| 20D | +0.008 | +0.054 | +0.046 | 68.2% | 70.8% | 24 | n/a |
| 60D | -0.548 | -0.540 | +0.008 | 0.0% | 0.0% | 6 | n/a |

## Risk-state metrics

- Current Stress AUC 20D: 0.393
- Model D Stress AUC 20D: 0.400

## Pre-registered evaluation gate

- ✅ Freeze integrity: expected Model-D version only: `WTI_MODEL_D_FROZEN_2026-09-02_v1`
- ❌ Source-health OK rate >= 95%: `87.8%`
- ✅ Model D 20D IC > Current 20D IC: `D +0.054 vs Current +0.008`
- ✅ Model D absolute 20D IC > 0: `+0.054`
- ✅ Model D Direction 20D >= 50% with at least 20 extreme signals: `70.8%; signals=24`
- ❌ Model D Stress AUC >= 0.55 and >= Current with adequate event/non-event counts: `D 0.400 vs Current 0.393; events=25, non-events=32`

## Verdict: **NO_DECISION_COLLECTING**

No model decision is allowed yet. The holdout is still collecting matured 20D outcomes.
