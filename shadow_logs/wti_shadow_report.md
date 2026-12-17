# WTI Shadow Holdout Evaluation

Generated UTC: `2026-12-17T03:35:21.582959+00:00`

Stage: **COLLECTING**

Frozen model: `WTI_MODEL_D_FROZEN_2026-09-02_v1`

Eligible observations: **71**

## Matured outcomes

- 5D: 64
- 20D: 51
- 60D: 12

## Horizon metrics

| Horizon | Current IC | Model D IC | Δ D−Current | Current Direction | Model D Direction | D Signals | Bootstrap P(Δ>0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5D | +0.064 | +0.064 | -0.000 | 62.1% | 71.0% | 31 | n/a |
| 20D | +0.103 | +0.156 | +0.053 | 62.5% | 66.7% | 18 | n/a |
| 60D | -0.559 | -0.545 | +0.014 | 0.0% | 0.0% | 6 | n/a |

## Risk-state metrics

- Current Stress AUC 20D: 0.483
- Model D Stress AUC 20D: 0.492

## Pre-registered evaluation gate

- ✅ Freeze integrity: expected Model-D version only: `WTI_MODEL_D_FROZEN_2026-09-02_v1`
- ❌ Source-health OK rate >= 95%: `93.4%`
- ✅ Model D 20D IC > Current 20D IC: `D +0.156 vs Current +0.103`
- ✅ Model D absolute 20D IC > 0: `+0.156`
- ❌ Model D Direction 20D >= 50% with at least 20 extreme signals: `66.7%; signals=18`
- ❌ Model D Stress AUC >= 0.55 and >= Current with adequate event/non-event counts: `D 0.492 vs Current 0.483; events=25, non-events=26`

## Verdict: **NO_DECISION_COLLECTING**

No model decision is allowed yet. The holdout is still collecting matured 20D outcomes.
