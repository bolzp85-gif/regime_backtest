# Nasdaq 100 Current-only Risk-State Future Shadow

Generated UTC: `2026-12-18T02:50:14.802787+00:00`

Stage: **COLLECTING**

Verdict: **NO_DECISION_COLLECTING**

Shadow start: **2026-09-13**

Matured 20D observations: **46**

## Absolute Risk-State metrics

- Stress AUC: `0.712`
- Phase-median AUC: `n/a`
- Score<=40 stress rate: `87.5%`
- Score>=60 stress rate: `66.7%`
- Stress-rate gap: `+20.8%`
- Score vs lower FwdVol: `+0.716`
- Score vs better FwdMAE: `+0.123`

## Descriptive early-warning episodes

- Stress episode onsets: **2**
- Prior Score<=40 alert rate: `100.0%`
- Median earliest alert lead: `13.0 eligible observations`

## Gate

- ✅ **Infrastructure** — Frozen model/core/config integrity: `OK`
- ❌ **Infrastructure** — Source-health OK rate >=95%: `70.6%`
- ⏳ **Current Risk-State** — Absolute Stress AUC >=0.60: `0.712`
- ⏳ **Current Risk-State** — Phase-median Stress AUC >=0.55: `n/a`
- ⏳ **Current Risk-State** — Stressrate Score<=40 minus Score>=60 >=5pp: `+20.8%`
- ⏳ **Current Risk-State** — Higher score relates to lower forward realized volatility: `+0.716`
- ⏳ **Current Risk-State** — Higher score relates to better forward MAE: `+0.123`
- ⏳ **Time-block Stability** — AUC >0.50 in >=50% of complete 60-observation blocks: `n/a · blocks=0`
- ⏳ **Time-block Stability** — Positive stress-gap in >=50% of complete 60-observation blocks: `n/a · blocks=0`

## Interpretation

This experiment validates Current only as a Risk-/Stress-State filter. It does not test or claim directional return prediction.

The early-warning episode table is descriptive and is not an optimization input or promotion gate.
