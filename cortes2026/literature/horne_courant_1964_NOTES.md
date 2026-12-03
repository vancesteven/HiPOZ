# Horne & Courant (1964) — transcription notes

**Citation:** Horne, R. A. and Courant, R. A. (1964), "The Electrical Conductivity of
Aqueous Electrolytic Solutions near the Freezing Point," *J. Phys. Chem.* **68**(5),
1258–1260 (Note). Arthur D. Little, Inc., Cambridge, MA. Received December 13, 1963.
Source file: `papers/horne1964electrical.pdf` (3-page scan; the first PDF page also
carries the tail of an unrelated Note on TcZn6 decomposition, ignored here).

Transcribed by Claude Code, 2026-12-01.
Status: checked by re-reading (independent re-digitization at different dpi); **not signed off**.

## What the Note contains — and what was transcribed

**The Note contains no printed data tables.** All primary results appear only as three
figures; the two data-bearing ones were digitized:

| Item | Journal p. | PDF p. | Content | Transcribed to |
|---|---|---|---|---|
| Figure 1 | 1259 | 2 | Specific conductance (ohm⁻¹ cm⁻¹) of aqueous 0.100 *M* KCl, −1 to +9 °C, 1 atm; solid curve through filled-dot data, dashed straight line = extrapolation of the high-T linear trend | `horne_courant_1964_kcl_specific_conductance.csv` (25 rows; 3 flagged uncertain, 2 more flagged approximate/clipped) |
| Figure 2 | 1259 | 2 | Arrhenius activation energy Eₐ (kcal/mole) of electrical conduction of the same 0.100 *M* KCl solution, −1 to +9 °C; 18 open-circle points + smooth curve | `horne_courant_1964_kcl_activation_energy.csv` (18 rows; none ambiguous) |
| Figure 3 | 1260 | 3 | Comparison, 0–100 °C, of relative water-cluster size S_T/S₀ (Némethy & Scheraga), relative viscosity of pure water η_T/η₀, and reciprocal relative limiting equivalent conductivity (Λ_T/Λ₀)⁻¹ (values quoted from Robinson & Stokes) | **Not transcribed** — derived/literature comparison quantities, not Horne & Courant measurements |

Because the values come from a figure digitization of a 1964 scan, not a printed table,
they should be treated as graph readings: estimated digitization uncertainty is
±0.05 °C in T, ±5×10⁻⁶ ohm⁻¹ cm⁻¹ in κ, ±0.02 kcal/mole in Eₐ (reproducibility
between the independent 600-dpi and 450-dpi digitizations was ~5× better than this).
Ambiguous points are flagged in the CSV `note` column; the most important are the
merged pair of markers at T≈5.1 °C and two possible markers at T≈5.4 and ≈5.6 °C in
Figure 1 that cannot be distinguished from line-weight artifacts of the scan.

## Quantity definitions

- **Specific conductance κ** (Fig. 1): ordinary specific (volume) conductivity in
  ohm⁻¹ cm⁻¹ (= S/cm), as measured. Units kept as published; multiply by 10⁵ to get
  µS/cm (e.g., 0.007132 ohm⁻¹ cm⁻¹ = 7132 µS/cm). Concentration is molar (0.100 mol/L),
  not molal.
- **Activation energy Eₐ** (Fig. 2): derived by the authors from the Fig. 1 curve with
  the integrated Arrhenius form Eₐ = (log K₂ − log K₁)·4.576·T₂T₁/ΔT (their eq. 1,
  4.576 = 2.303·R in cal mol⁻¹ K⁻¹). These are finite differences of Fig. 1, **not
  independent measurements**. Eₐ rises to a maximum of ~4.28 kcal/mole near 3 °C, then
  drops sharply toward the freezing point (1.44 kcal/mole at −0.8 °C). The authors could
  not obtain reproducible Eₐ at the freezing point itself because of supercooling.

## Experimental details (from the Note, p. 1259)

- Precision conductivity bridge and thermostatic bath as described in Horne & Frysinger,
  *J. Geophys. Res.* **68**, 1967 (1963). No cell-constant calibration details are given
  in the Note itself.
- Cell: parallel-plate platinized-platinum electrodes; for sub-freezing runs they also
  tried expendable capillary cells with snarls of platinized Pt wire (unnecessary —
  freezing did not damage the plate cells).
- Bath stability ±0.05 °C, equivalent to ±0.000011 conductivity units; expected
  deviation <0.14%, but measured average deviation was ~0.28% (at 2.64 °C).
- Supercooling occurred in all runs (resistance kept rising smoothly below the freezing
  point, then jumped when freezing finally occurred).
- 0.100 M KCl freezing point is ≈ −0.33 °C; points below that are supercooled liquid.

## Consistency check

Interpolating the digitized Fig. 1 curve to 0 °C gives κ ≈ 0.00714–0.00715
ohm⁻¹ cm⁻¹, in good agreement with the Jones & Bradshaw (1933) 0.1-demal KCl standard
at 0 °C (0.0071379 ohm⁻¹ cm⁻¹) — a useful sanity check on the digitization and on the
authors' absolute scale, though 0.1 M and 0.1 D differ slightly.

## Relation to the HiPOZ 1-bar benchtop measurements

The lab's benchtop series covers NaCl/KCl/sea-salt solutions at 1 bar from +25 down to
−10 °C; Horne & Courant cover 0.100 M KCl from −1 to +9 °C, i.e., the low-temperature
end of that range, including slightly supercooled states. Overlap points:

- Direct comparison is possible for ~0.1 mol/L KCl between −1 and +9 °C: their κ runs
  from ~7020 µS/cm (−1 °C) to ~9020 µS/cm (+8.3 °C). This sits between the lab's
  2070/2764 µS/cm and 15000 µS/cm KCl standards, so comparison requires either a
  matching ~0.1 M KCl solution or interpolation in concentration.
- The main scientific content is the *shape* of κ(T) near freezing: a clear downward
  change of slope below ~2 °C (the data fall above the dashed linear extrapolation of
  the warmer trend), i.e., the Arrhenius activation energy collapses approaching the
  freezing point. Benchtop runs extending to −10 °C (supercooled or brine-pocketed)
  can test whether this near-freezing flattening appears in NaCl and sea-salt
  solutions too; Horne & Courant argue (via their Fig. 3 and refs. 9–10) that for sea
  water up to 5 ppt chlorinity the Eₐ maximum tracks the temperature of maximum
  density.
- Caveat for fitting: these are graph-digitized, molar-concentration data with ~0.3%
  experimental scatter; they are suitable as a qualitative/semi-quantitative check on
  low-temperature extrapolations of conductivity models (e.g., McCleskey-type T
  dependence below 5 °C), not as calibration-grade reference values.

## Independent cross-check (ChatGPT digitization, 2026-12-02)

The PI supplied an independent 20-point ChatGPT digitization of Fig. 1. Verdict after a
direct re-measurement of the scan's axis (label centroids −1…10 → 121.4 px/°C; the plot's
left frame IS the −1 tick):

- **κ agrees marker-for-marker to ~0.1–0.3%** (digit-close below +1 °C), and both give
  κ(0 °C) ≈ 0.00714 = Jones–Bradshaw. The conductance scale of this file is solid.
- **Temperature scale: this file is right; the ChatGPT values run high at the warm end.**
  Direct axis-anchored measurements of three discriminating markers give T = 6.80, 7.02
  and 8.4 ± 0.1 °C, vs 6.76/6.95/8.30 here (within our ±0.05 except the flagged frame
  point) and 6.97/7.16/8.67 in the ChatGPT set (+0.15–0.25 °C systematic).
- The flagged frame point was updated 8.30 → **8.40** (κ set to the 0.0090 frame value);
  no figure or interpolation changes anywhere downstream (flagged rows are already
  excluded from interpolation support; the panels use only the 5 °C value).
- The ChatGPT set found no markers at our uncertain 5.38/5.62 °C rows (supporting the
  line-thickening interpretation, flags retained) but also missed the clean 4.89/4.96 °C
  pair, so absence there is weak evidence.
