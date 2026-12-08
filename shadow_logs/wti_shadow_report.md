# WTI Shadow Holdout Evaluation

Generated UTC: `2026-12-08T08:42:03.743525+00:00`

Stage: **COLLECTING**

Frozen model: `WTI_MODEL_D_FROZEN_2026-09-02_v1`

Eligible observations: **65**

## Matured outcomes

- 5D: 60
- 20D: 45
- 60D: 7

## Horizon metrics

| Horizon | Current IC | Model D IC | Δ D−Current | Current Direction | Model D Direction | D Signals | Bootstrap P(Δ>0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5D | +0.015 | +0.001 | -0.014 | 56.0% | 66.7% | 27 | n/a |
| 20D | +0.028 | +0.093 | +0.065 | 50.0% | 50.0% | 12 | n/a |
| 60D | n/a | n/a | n/a | 0.0% | 0.0% | 4 | n/a |

## Risk-state metrics

- Current Stress AUC 20D: 0.429
- Model D Stress AUC 20D: 0.442

## Pre-registered evaluation gate

- ✅ Freeze integrity: expected Model-D version only: `WTI_MODEL_D_FROZEN_2026-09-02_v1`
- ❌ Source-health OK rate >= 95%: `92.9%`
- ✅ Model D 20D IC > Current 20D IC: `D +0.093 vs Current +0.028`
- ✅ Model D absolute 20D IC > 0: `+0.093`
- ❌ Model D Direction 20D >= 50% with at least 20 extreme signals: `50.0%; signals=12`
- ❌ Model D Stress AUC >= 0.55 and >= Current with adequate event/non-event counts: `D 0.442 vs Current 0.429; events=21, non-events=24`

## Verdict: **NO_DECISION_COLLECTING**

No model decision is allowed yet. The holdout is still collecting matured 20D outcomes.
