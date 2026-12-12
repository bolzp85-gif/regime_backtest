# WTI Shadow Holdout Evaluation

Generated UTC: `2026-12-12T12:31:07.944495+00:00`

Stage: **COLLECTING**

Frozen model: `WTI_MODEL_D_FROZEN_2026-09-02_v1`

Eligible observations: **68**

## Matured outcomes

- 5D: 63
- 20D: 48
- 60D: 9

## Horizon metrics

| Horizon | Current IC | Model D IC | Δ D−Current | Current Direction | Model D Direction | D Signals | Bootstrap P(Δ>0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5D | +0.058 | +0.056 | -0.001 | 60.7% | 70.0% | 30 | n/a |
| 20D | +0.059 | +0.117 | +0.058 | 57.1% | 60.0% | 15 | n/a |
| 60D | n/a | n/a | n/a | 0.0% | 0.0% | 6 | n/a |

## Risk-state metrics

- Current Stress AUC 20D: 0.423
- Model D Stress AUC 20D: 0.430

## Pre-registered evaluation gate

- ✅ Freeze integrity: expected Model-D version only: `WTI_MODEL_D_FROZEN_2026-09-02_v1`
- ❌ Source-health OK rate >= 95%: `93.2%`
- ✅ Model D 20D IC > Current 20D IC: `D +0.117 vs Current +0.059`
- ✅ Model D absolute 20D IC > 0: `+0.117`
- ❌ Model D Direction 20D >= 50% with at least 20 extreme signals: `60.0%; signals=15`
- ❌ Model D Stress AUC >= 0.55 and >= Current with adequate event/non-event counts: `D 0.430 vs Current 0.423; events=22, non-events=26`

## Verdict: **NO_DECISION_COLLECTING**

No model decision is allowed yet. The holdout is still collecting matured 20D outcomes.
