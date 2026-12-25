# Gold D1 + V1 Dual-Output Future Shadow

Generated UTC: `2026-12-25T03:25:59.717088+00:00`

Stage: **COLLECTING**

Verdict: **NO_DECISION_COLLECTING**

Shadow start: **2026-09-13**

## D1 Direction Context

- Matured 20D: **53**
- IC20: `-0.738`
- Direction20: `92.5%`
- Extreme signals: **40**

## V1 Volatility-State

- Matured 20D: **53**
- High-Vol AUC: `0.560`
- Phase-median AUC: `n/a`
- Q20-Q80 High-Vol gap: `+0.0%`
- Score vs lower FwdVol: `+0.144`

## Gates

- ✅ **Infrastructure** — Frozen core/spec integrity: `OK`
- ⏳ **D1 Direction** — D1 IC20 >= +0.05: `-0.738`
- ⏳ **D1 Direction** — D1 Direction20 >=50%: `92.5%`
- ⏳ **D1 Direction** — Enough extreme D1 signals: `40 / 30`
- ⏳ **D1 Direction** — Positive IC in >=50% complete 60-observation blocks: `n/a · blocks=0`
- ⏳ **V1 Volatility** — V1 High-Vol AUC >=0.60: `0.560`
- ⏳ **V1 Volatility** — V1 phase-median AUC >=0.55: `n/a`
- ⏳ **V1 Volatility** — V1 Q20-Q80 High-Vol gap >=5pp: `+0.0%`
- ⏳ **V1 Volatility** — V1 score relates >=+0.10 to lower future volatility: `+0.144`
- ⏳ **V1 Volatility** — AUC >0.50 in >=50% complete 60-observation blocks: `n/a · blocks=0`

## Interpretation

D1 and V1 are evaluated as separate outputs. No combined Gold score is inferred from this shadow.

V1 high-vol events use the PIT threshold stored on the original observation date. The threshold is never re-estimated when the future outcome matures.
