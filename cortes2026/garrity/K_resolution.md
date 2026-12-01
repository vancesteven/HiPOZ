# Which cell constant for Rose Garrity's 2026-02-19 Gamry run?

Dated: 2026-12-01. Companion table: `K_resolution.csv` (same directory; one
row per sweep/check, `block` column separates the four evidence blocks).

Inputs: `rosedata_20260219_fits.csv` (CPE fits, 10–100 kHz, as
`fit_rosedata.py`), `garrity_probe_readings.csv` (p.1, 2026-02-05),
`data/20260618` (standards re-measured 6/18, sweeps identified by LABNOTES.md
p.7 times), `gamryTools.CalStdFit` bottle σ(T) tables (cubic, as
fit_rosedata), `vessel_1bar_check.sigma_prior_nacl` (McCleskey 2011 Table 3
NaCl, 0.5–1.0 mol/kg), `sigmaElectricMcCleskey2012.elecCondMcCleskey2012`
(MC12). Methodology follows `vessel_1bar_check.py`: standards against the
bottle table at measured T through the implied K = σ_prior(T)·Z, NaCl against
McCleskey (2011). m = 1.0 mol/kg is evaluated at the table's 0.9999 edge
(negligible). MC12 is validated for I_eff 0.0004–0.7 mol/kg (chlorides:
exactly 0.7, `mccleskey_validity_limits.py`), so it covers both KCl standards
(0.0185, 0.1175 mol/kg) and NaCl 0.5, but not NaCl ≥ 0.75.

## The question

Her two KCl standards give cell constants 3% apart: K = 101.42 m⁻¹ from the
15 mS/cm bottle, 98.40 m⁻¹ from the 2764 µS/cm bottle. Her probe read both
bottles within 1% of nominal (LABNOTES p.1), so neither bottle label looked
bad. Which K is right?

## 0. The flat-25 °C hypothesis is ruled out first

`fit_rosedata.py` already evaluates the bottle σ(T) tables at each sweep's
measured T (295.86–295.88 K = 22.71–22.73 °C) via CalStdFit, not at the 25 °C
label value. Linear vs cubic interpolation of the tables changes K by < 0.05%
(`K_resolution.csv`, K_bottle vs K_bottle_linear). The 3.07% gap survives the
T correction, so T handling does not explain it.

## 1. Standards against their bottle tables and MC12 (Feb 19)

| Standard | T (°C) | Z (Ω, triplet) | σ_bottle(T) S/m | σ_MC12(T) S/m | K_bottle (m⁻¹) | K_MC12 (m⁻¹) |
|---|---|---|---|---|---|---|
| 15 mS (0.1175 mol/kg) | 22.71 | 71.036–71.133 | 1.4268 | 1.4467 | 101.36–101.50 (mean 101.42) | 102.77–102.91 |
| 2764 µS (0.0185 mol/kg) | 22.72–22.73 | 371.85–372.51 | 0.2643–0.2644 | 0.2479 | 98.29–98.48 (mean 98.40) | 92.18–92.36 |

MC12 at each bottle's stated composition (g KCl per kg water, `gamryTools.wKCl_ppt`) vs its own label at 25.00 °C:

- 80 mS bottle (0.6998 mol/kg): label/MC12 = +0.02% — composition metadata consistent.
- 15 mS bottle (0.11749 mol/kg): −0.71% — consistent.
- **2764 µS bottle (0.018537 mol/kg): +6.68%** — the stated 1.382 g/kg cannot
  produce 2764 µS/cm per MC12 (0.018537 mol/kg KCl ≈ 2590 µS/cm; 2764 µS/cm
  needs ≈ 0.0199 mol/kg ≈ 1.48 g/kg). Its composition metadata is unusable
  as a reference, so K_MC12 = 92.3 for that bottle means nothing. The bottle's
  σ label itself is corroborated by her probe (mean 2748.7 = 99.4% of
  nominal), so the σ(T) table — not the composition — is what the 2764-based
  K rests on.

Verdict of this block: the 15 mS bottle is validated two independent ways
(its σ(T) table against MC12 at its stated composition, −1.4% at 22.7 °C;
probe 99.1% of nominal); the 2764 bottle only one way (probe). Nothing here
convicts the 2764 *bottle*, but only the 15 mS K is composition-checked.

## 2. Her own NaCl triplets vs McCleskey (2011), 0.5–1.0 mol/kg

σ_MC11(m, T_sweep) from `vessel_1bar_check.sigma_prior_nacl`; deviations are
triplet means (per-sweep rows in the CSV):

| m (mol/kg) | T (°C) | σ_MC11 (S/m) | K implied by MC11 (m⁻¹) | dev under K=101.42 | dev under K=98.40 |
|---|---|---|---|---|---|
| 0.50 | 22.74 | 4.443 | 100.42 | +0.99% | −2.02% |
| 0.75 | 22.66 | 6.315 | 102.43 | −0.98% | −3.94% |
| 1.00 | 22.67 | 8.041 | 98.56 | +2.90% | −0.17% |

Mean implied K = 100.47, but the molality-to-molality scatter (sd 1.9 m⁻¹,
±2%) is as large as the K gap, so MC11 alone is only mildly discriminating:
RMS deviation 1.86% under K15 vs 2.56% under K2764, and under K2764 all three
molalities sit systematically low (−0.2 to −3.9%) while under K15 they
straddle MC11. The ±2% scatter is NOT Gamry noise (triplet Z CV ≤ 0.16%) —
see the probe block: it is in the solutions.

## 3. Probe cross-check (the cleanest internal arbiter)

Her 2/5 probe readings were almost certainly temperature-compensated to 25 °C
(LABNOTES p.4; at 25 °C they sit within −1.3 to +2.4% of MC11, vs +5–7% if
taken as raw 22.6 °C values). Correcting each compensated reading back to the
Gamry sweep T with MC11's T-dependence (MC12's T-*ratio* at 1.5 and 2.0,
shape only, where MC11 is not tabulated):

| m (mol/kg) | σ_probe at 25 °C (S/m) | σ_probe at Gamry T | K implied = σ_probe·Z (m⁻¹) | Gamry(K15)/probe − 1 | Gamry(K2764)/probe − 1 |
|---|---|---|---|---|---|
| 0.50 | 4.690 | 4.479 | 101.24 | +0.18% | −2.81% |
| 0.75 | 6.536 | 6.233 | 101.09 | +0.32% | −2.67% |
| 1.00 | 8.636 | 8.238 | 100.97 | +0.44% | −2.55% |
| 1.50 | 12.180 | 11.633 | 102.28 | −0.84% | −3.80% |
| 2.00 | 14.543 | 13.900 | 101.01 | +0.40% | −2.59% |

Two things:

1. **The probe-implied K is 101.32 ± 0.56 m⁻¹** (all five molalities; 101.10
   over the MC11-covered 0.5–1.0) — within 0.1–0.4% of K15 = 101.42 and 3%
   above K2764 = 98.40. The probe itself read the KCl bottles 0.5–0.9% *low*
   (p.1), so if anything the probe-implied K is biased low by that much,
   moving it toward (or past) 101.4, further from 98.4.
2. **Both instruments see the same per-solution deviations from MC11**
   (probe at 25 °C: +0.8, −1.3, +2.4% for 0.5/0.75/1.0; Gamry under K15:
   +1.0, −1.0, +2.9%). The Gamry/probe ratio is constant across all
   molalities to ±0.4% (excluding 1.5 m, −0.8%, whose T-ratio is the least
   certain). So the ±2% scatter in block 2 is real concentration scatter in
   her solutions, and once it cancels (same solutions in both instruments),
   K15 reconciles Gamry and probe at the 0.3% level.

## 4. June 18 re-measurement: the gap is a Feb 19 artifact

LABNOTES p.7 identifies the 6/18 sweeps in `data/20260618` (all labelled
Default) as the standards, measured ascending: 84 µS 10:21, 2764 µS 10:28,
15 mS 10:33, 80 mS 10:38. Fitting them identically (CPE, 10–100 kHz) against
the bottle tables at measured T (20.75 °C):

| Standard | Z (Ω, triplet mean) | K_bottle (m⁻¹) |
|---|---|---|
| 2764 µS | 396.88 | 100.85 ± 0.14 |
| 15 mS | 73.14 | 100.47 ± 0.09 |
| 80 mS | 13.86 | 102.49 ± 0.14 |

**K15/K2764 = 0.9962 on June 18, vs 1.0307 on Feb 19.** This ratio is
geometry-independent (any change of cell constant between runs cancels), so
the two bottle σ(T) tables are mutually consistent to 0.4% — the 3% gap is
specific to the Feb 19 run, not to the tables or the standardization
convention. The absolute June K (100.5–100.9) also lands within 1% of the
Feb 19 K15 and 2.3% above K2764, though that comparison is softer (p.7 notes
leads on probe contacts 1 and 3; the Feb lead configuration for the main run
is not recorded — cf. the `1MNaClLeads1and3` test triplet).

Likely mechanism for Feb 19: **measurement order.** The 15 mS standard was
run at 10:13, the 5.4× more dilute 2764 µS at 10:24, from a cell that had
just held 15 mS fluid. The 2764 aliquot read 3.0% more conductive than its
bottle table (equivalently Z 3% low → K 3% low); carryover of only ~0.7% of
the cell volume of 15 mS fluid produces exactly that (Δσ/σ ≈ x·(15000 −
2764)/2764 ≈ 4.4x). Dilute standards are also the more fragile to CO₂ uptake
and evaporation. On June 18, run dilute-to-concentrated, the gap vanishes.
This is a consistent hypothesis (order, sign, and size all match), not a
proven one; it is also unfalsifiable from the Feb data alone.

## The 2 mol/kg oddity (README: "reads low, unexplained")

Neither K fixes it, and no K can: K is a single multiplier, and the deviation
is from the *shape* of σ(m). Extrapolating her own 0.5–1.5 mol/kg molar
conductivity (Λ = σ/m linear in √m) to 2.0 predicts 14.47 S/m under K15
(14.04 under K2764); observed is 13.96 (13.54) — **−3.56% under either K**.
But the triplet is internally tight (Z CV 0.08%), and the probe agrees with
the Gamry at 2.0 (K15: +0.40%; see block 3) just as well as at every other
molality. So the Gamry measured what was in the beaker correctly; the "low"
2.0 is either (a) the solution itself (prep error ~3–4%, within the ±2–3%
prep scatter seen at 0.5–1.0, or incomplete dissolution at 116.9 g/kg), or
(b) the linear-√m extrapolation over-predicting — real Λ(√m) curvature
steepens above ~1.5 mol/kg (MC12, outside its validity, puts 2.0 mol/kg at
15.2 S/m at 22.7 °C, but MC12 is known to over-predict beyond I = 0.7, so no
prior here is trustworthy at the 3% level). Since both of her instruments
agree at 2.0, (a) and (b) cannot be separated; the point is an outlier with
respect to the m-trend regardless of K, and the K decision does not hinge
on it.

## RECOMMENDATION (pending Steve's sign-off)

**Adopt K = 101.4 m⁻¹ (the 15 mS/cm standard): use the `sigma_Sm_K15mS`
column of `rosedata_20260219_fits.csv` for the Cortes compilation. Discard
K = 98.4 (2764 µS). Residual uncertainty on σ: ~1%.**

Four independent lines, none opposing:

1. Composition check: the 15 mS bottle's σ(T) table is consistent with MC12
   at its stated composition (−0.7 to −1.4%); the 2764 bottle's composition
   metadata is internally inconsistent by 6.7% and cannot be checked.
2. MC11 arbitration on her 0.5–1.0 mol/kg NaCl: RMS 1.9% under K15 vs 2.6%
   (all-negative) under K2764 — mildly pro-K15, limited by ±2% solution prep
   scatter.
3. Probe: implied K = 101.3 ± 0.6 m⁻¹ (within 0.4% of K15, 3% from K2764),
   with the Gamry/probe ratio constant across all five molalities under K15.
4. June 18 re-run: the two standards agree to 0.4% when measured
   dilute-to-concentrated, so the Feb 19 2764 µS sweep (likely carryover
   from the preceding 15 mS aliquot) is the anomaly, not the convention.

No T-corrected third K is needed: the bottle tables were already evaluated at
measured T (block 0).

Remaining uncertainty / caveats:

- The carryover mechanism is a hypothesis (consistent in order, sign, size;
  not provable from the data).
- The probe-implied K inherits the probe's own ~0.5–0.9% low reading of the
  KCl bottles; the June 18 absolute K (100.5–100.9) may sit on a different
  lead configuration. Together these bracket K at roughly 100.5–102, i.e.
  101.4 ± 1% — carried into σ, ~1% on top of the fit uncertainties.
- MCCLESKEY2011 tables are transcribed from conductivity-jpl and not yet
  checked against the paper (standing caveat, `vessel_1bar_check.py`).
- The 2.0 mol/kg point should be flagged (solution-level −3.6% vs the
  m-trend) and the `Default` triplet left out (content unknown) when merging.
- The June 18 80 mS standard implies K 2% above the other two (102.49);
  low-Z (13.9 Ω) electrode polarization is the suspect. Not pursued here; it
  does not affect the Feb 19 choice, but argues for mid-range standards.

Provenance: all numbers from the analysis script run 2026-12-01 (venv CPython,
this repo at branch hipozgenai), which regenerates `K_resolution.csv`;
standards/NaCl fits are those of `rosedata_20260219_fits.csv` (unmodified),
June 18 sweeps fitted fresh with identical settings.
