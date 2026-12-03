# Our σ(P) pipeline vs Diaz's quick analyses (zAnalysis configs)

2026-11-30. Prompted by Steve comparing the AGU poster panels against Diaz's
quick plots (saved here as `5 wt% NaCl HPLT.png` and `10 wt% NaCl HPLT.png`).
Numbers regenerate with `python cortes2026/diaz/compare_config_sigma.py`
(matches all 650 Nov-2026 sweeps between `diaz_hp_sweep_fits.csv` and the
`data/202611*/zAnalysis*.csv` configs that Diaz's plots draw from).

## The fitting is not the difference

Across all 650 matched sweeps our CPE-fit resistance agrees with the configs'
`Z_Ohm` to **±0.02 %** (dR% column). Every visible discrepancy is a calibration
or anchoring choice, and because each choice is a constant multiplier per
isotherm, it shifts 1 bar and 200 MPa by the same percentage — none of them can
tilt a curve. The pressure *ratios* (everything on the poster hero) are
identical in both analyses.

## Series by series (net% = our plotted σ vs Diaz's, at every pressure)

**NaCl 1.9 m ("10 wt%", Nov 20–24): identical, ≤0.05 %.** Both analyses use the
Nov 19 17:21 True Standard (config K = 116.56; ours 116.58) and neither anchors
to McCleskey (outside its validity; the 1.13–1.18 factors MC12 would have
implied are recorded in `sigma_P_main_anchor_factors.csv` with applied=False).
The two plots agree: 1 °C runs 7.67→8.15 S/m, 29.6 °C runs 14.1→14.65 in both.

**NaCl 0.9 m ("5 wt%", Nov 16–19): ours +3.0 % (warm) to +7.4 % (cold).**
Two compounding choices:
1. *Which standard calibrates the week.* The configs retroactively rescale all
   of Nov 16–19 to the Nov 19 **post-repair** standard (K = 116.56). Our
   pipeline keeps the series on its own in-configuration calibration
   ('prior_nov17', K = 120.09 from the first 1-bar step of the Nov 17 24.8 °C
   isotherm against McCleskey 2011; Nov 16 similarly at 120.36), because the
   potentiostat repair falls between this series and the Nov 19 standard.
   Effect: our raw σ is +3.0–3.3 % at every pressure.
2. *Per-isotherm McCleskey anchoring* in the poster/main figure: factor 1.000
   on the warm isotherms growing to 1.023 (11.5 °C) and 1.044 (7.0 °C) — the
   known post-repair cold-side 1-bar offset.

The Nov 19 2 °C sweeps are in **no pushed config** (the remote
zAnalysis20261119.csv holds only the standard row), so Diaz's plot of that
isotherm comes from a local analysis; assuming his K = 116.56, the same +3.0 %
plus our 1.0306 anchor gives net +6.1 %, which matches his plotted 2 °C
isotherm (≈4.17 S/m at 1 bar vs our 4.45).

**KCl 0.70 (Nov 5–12): ours −1.9 % to +0.6 %.** Both use the same standard
(K ≈ 120.6; raw σ agree to 0.05 %); the poster's McCleskey (2011) anchors
(0.981–1.005) make ours up to ~2 % lower, most visibly the 29.5 °C Nov 11-12
run (−1.9 %).

## On "lower at 1 bar, higher at pressure"

Since every assumption is a per-isotherm constant and the R fits agree, a
steeper rise in one analysis than the other cannot be real. Eyeballing scatter
clouds against our curves can create that impression: our baseline is the
*first* ambient step only, while the config clouds contain every 1-bar sweep
including the post-decompression return (0.3–0.7 pp higher) and settling
drift; conversely our pressure steps are means of settled sweeps with
transients excluded. Both are sub-percent effects.

## One-line summary

Diaz's quick analysis is internally consistent against the lab's single best
standard; the paper pipeline ties each series' absolute scale to the published
McCleskey reference wherever that reference is valid, and records every factor
it applied or declined to apply (`../nacl_sigma_P/sigma_P_main_anchor_factors.csv`).
