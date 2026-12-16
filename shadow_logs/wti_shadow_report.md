# WTI Shadow Holdout Evaluation

Generated UTC: `2026-12-16T10:20:52.135219+00:00`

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
| 5D | +0.082 | +0.081 | -0.001 | 62.1% | 71.0% | 31 | n/a |
| 20D | +0.132 | +0.185 | +0.054 | 62.5% | 66.7% | 18 | n/a |
| 60D | -0.378 | -0.357 | +0.021 | 0.0% | 0.0% | 6 | n/a |

## Risk-state metrics

- Current Stress AUC 20D: 0.483
- Model D Stress AUC 20D: 0.492

## Pre-registered evaluation gate

- ✅ Freeze integrity: expected Model-D version only: `WTI_MODEL_D_FROZEN_2026-09-02_v1`
- ❌ Source-health OK rate >= 95%: `93.4%`
- ✅ Model D 20D IC > Current 20D IC: `D +0.185 vs Current +0.132`
- ✅ Model D absolute 20D IC > 0: `+0.185`
- ❌ Model D Direction 20D >= 50% with at least 20 extreme signals: `66.7%; signals=18`
- ❌ Model D Stress AUC >= 0.55 and >= Current with adequate event/non-event counts: `D 0.492 vs Current 0.483; events=25, non-events=26`

## Verdict: **NO_DECISION_COLLECTING**

No model decision is allowed yet. The holdout is still collecting matured 20D outcomes.
