# Gold D1 + V1 Dual-Output Future Shadow

Generated UTC: `2026-12-01T12:19:23.109334+00:00`

Stage: **COLLECTING**

Verdict: **NO_DECISION_COLLECTING**

Shadow start: **2026-09-13**

## D1 Direction Context

- Matured 20D: **36**
- IC20: `-0.671`
- Direction20: `100.0%`
- Extreme signals: **30**

## V1 Volatility-State

- Matured 20D: **36**
- High-Vol AUC: `0.331`
- Phase-median AUC: `n/a`
- Q20-Q80 High-Vol gap: `-50.0%`
- Score vs lower FwdVol: `-0.383`

## Gates

- ✅ **Infrastructure** — Frozen core/spec integrity: `OK`
- ⏳ **D1 Direction** — D1 IC20 >= +0.05: `-0.671`
- ⏳ **D1 Direction** — D1 Direction20 >=50%: `100.0%`
- ⏳ **D1 Direction** — Enough extreme D1 signals: `30 / 30`
- ⏳ **D1 Direction** — Positive IC in >=50% complete 60-observation blocks: `n/a · blocks=0`
- ⏳ **V1 Volatility** — V1 High-Vol AUC >=0.60: `0.331`
- ⏳ **V1 Volatility** — V1 phase-median AUC >=0.55: `n/a`
- ⏳ **V1 Volatility** — V1 Q20-Q80 High-Vol gap >=5pp: `-50.0%`
- ⏳ **V1 Volatility** — V1 score relates >=+0.10 to lower future volatility: `-0.383`
- ⏳ **V1 Volatility** — AUC >0.50 in >=50% complete 60-observation blocks: `n/a · blocks=0`

## Interpretation

D1 and V1 are evaluated as separate outputs. No combined Gold score is inferred from this shadow.

V1 high-vol events use the PIT threshold stored on the original observation date. The threshold is never re-estimated when the future outcome matures.
