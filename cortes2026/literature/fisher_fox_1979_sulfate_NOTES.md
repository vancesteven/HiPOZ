# Fisher & Fox (1979) divalent sulfate transcription notes

**Citation:** Fisher, F. H. and Fox, A. P. (1979), "Divalent Sulfate Ion Pairs in Aqueous
Solutions at Pressures up to 2000 atm", *J. Solution Chem.* 8(4), 309–328.
Source scan: `papers/fisher1979sulfate.pdf` (20 PDF pages; journal pp. 309–328 = PDF pp. 1–20).
Transcribed by Claude Code, 2026-12-02, from page images rendered at 600 dpi, independently
re-read at 450 dpi, with 900-dpi zooms on every ambiguous cell; the (unreliable) text layer of
the scan was used only as a cross-check.
**Status: checked by re-reading; not signed off.**

## Files

| File | Contents | Rows (data) |
|---|---|---|
| `fisher_fox_1979_sulfate_tableII_conductance.csv` | Table II: all 12 blocks (4 salts × temperatures), Λ(c₀, P), Λ₀(P), σ_Λ(P), K_m(P), ΔV̄⁰(P), d(1 atm), log K_m quadratic fit coefficients + std. error | 1554 |
| `fisher_fox_1979_sulfate_tableI_water.csv` | Table I: water at 25 °C vs P (ε, η, ρ ratio, Bjerrum distance) | 9 |
| `fisher_fox_1979_sulfate_tableIII_summary.csv` | Table III: K_m, d, ΔV̄⁰, ΔK̄⁰ at 1 atm, all salts/temperatures | 12 |
| `fisher_fox_1979_sulfate_tableIV_comparison.csv` | Table IV: K_m and ΔV̄⁰ at 1/1000/2000 atm, conductance vs multistate models (incl. MnSO4 literature rows) | 14 |

## Table/figure inventory

| Item | Journal p. | PDF p. | Contents | Status |
|---|---|---|---|---|
| Fig. 1 | 310 | 2 | Relative pressure change of [MgSO4⁰] and sound absorption (curves a–f) | Not transcribed (figure) |
| Fig. 2 | 313 | 5 | Pressure conductance cell schematic | Not transcribed (figure) |
| Table I | 314 | 6 | Water constants at 25 °C vs P | CSV |
| Fig. 3 | 315 | 7 | σ vs d isobars, MgSO4 25 °C | Not transcribed (figure) |
| Fig. 4 | 316 | 8 | K_m vs d, MgSO4 25 °C | Not transcribed (figure) |
| Table II | 317–319 | 9–11 | Core experimental record (see below) | CSV |
| Table III | 320 | 12 | 1-atm summary K_m, d, ΔV̄⁰, ΔK̄⁰ | CSV |
| Fig. 5 | 321 | 13 | K_m(CaSO4) vs 1/T, this work vs literature | Not transcribed (figure; eqs. 8–9 below) |
| Fig. 6 | 322 | 14 | Λ at low c, CdSO4 (Duebner & Heise) and CaSO4 | Not transcribed (figure) |
| Table IV | 324 | 16 | K_m, ΔV̄⁰ at 1/1000/2000 atm: conductance vs models | CSV (contains the citable experimental ΔV̄⁰(P) comparisons) |
| Table V | 326 | 18 | Multistate model parameters used in Table IV | **Summarized below, not a CSV** — model input parameters, not experimental data |

Table II structure as actually found (the prompt's inventory said pp. 8–11; the table in fact
occupies PDF pp. 9–11 = journal 317–319, with the "Table II" header and Eq.-7 sentence on
p. 316 = PDF 8). Each journal page carries **four rotated blocks labeled (a)–(d), letters
restarting on every page**:

- p. 317: (a) MgSO4 15 °C d=11.91, (b) MgSO4 20 °C d=11.13, (c) MgSO4 25 °C d=11.58, (d) CaSO4 10 °C d=7.83
- p. 318: (a) CaSO4 15 °C d=8.89, (b) CaSO4 20 °C d=9.47, (c) CaSO4 25 °C d=10.61, (d) CaSO4 30 °C d=10.19
- p. 319: (a) CoSO4 15 °C d=12.50, (b) CoSO4 25 °C d=12.43, (c) NiSO4 15 °C d=13.47, (d) NiSO4 25 °C d=12.17

Within a block: rows = concentrations at 1 atm ("10⁴ (M)", 9–11 per salt, ca. 0.5–117 ×10⁻⁴ M,
plus the "0.0*" calculated-Λ₀ row in parentheses); columns = nominal pressures 1, 250, …, 2000
atm; below the Λ matrix, rows σ_Λ, K_m, ΔV̄⁰ at each pressure; then the per-block quadratic
`log K_m = a0 + a1×10⁻⁴ P − a2×10⁻⁸ P²` with its Std. Error. Unlike Fisher (1962) there is
**no raw-conductance appendix and no actual-run-pressure listing**: the printed pressures are
the nominal stations. Λ carries no printed unit (ohm⁻¹ cm² equiv⁻¹ inferred, flagged in the CSV
header). Concentrations are molar at 1 atm; at pressure c = c₀ × ρ-ratio of Table I (p. 314).
Molar→molal correction < 0.2 % up to 0.01 M (p. 314).

## Experimental details (Section 3, pp. 312–314)

- **Pressure cells:** cylindrical glass tube, ≈30 cm³, cupped glass partition + sliding Teflon
  plug + Viton diaphragm (Teflon ring) isolating the conductance section from pressurizing oil;
  Pt disc electrodes separated by a Pyrex spacer, 0.81-mm Pt wire sealed in glass (Fig. 2).
- **Atmospheric cells:** glass, ≈180 cm³, Pt electrodes at bottom; cell constants 0.12–30.0.
- **Temperature:** pressure cells in mineral-oil bath, stability better than ±0.005 °C;
  atmospheric cells better than ±0.01 °C.
- **Resistance:** Leeds and Northrup Jones Bridge model 4666.
- **Solutions:** Matheson, Coleman & Bell or AnalaR A.C.S. salts; weighed on Mettler B5C1000/M5
  (samples) and P1200 (solutions) in a temperature-stabilized room; preparation in a N₂ glove
  box; Culligan deionized water, specific resistance > 18×10⁶ Ω-cm (in-cell ≈ 5×10⁶ Ω-cm);
  water-conductance corrections from repeated runs; pressure cells monitored with KCl runs.
- **Analysis:** FHFP equation (eq. 7), Beronius-style three-parameter fit (Λ₀, d, K_m) at
  1 atm; at pressure d constrained to follow the Bjerrum-distance (inverse-ε) pressure
  dependence and only Λ₀, K_m varied. Activity coefficients from eq. (2) with the same d;
  I = 4cα. ΔV̄⁰(P) from a least-squares quadratic of log K_m vs P (eq. 5); ΔK̄⁰ from eq. (6).
  Dielectric constants: Owen–Miller–Cogan (extrapolated to 2000 atm; footnote: newer ε data
  change results < ~1 %, not significant); viscosity: Bett & Cappi; densities: Kell & Whalley
  to 1000 atm, extrapolated to 2000 atm.

## Headline numbers

- Introduction, p. 311 (exact wording): "From conductance data we find the pressure effect on
  the dissociation constant for the divalent sulfates to be nearly the same. Within 5%, the
  dissociation constant increases by a factor of 1.9 for a pressure change of 2000 atm."
  Conclusion, p. 327: "The effect of pressure is about the same for all the divalent sulfates,
  with K_m increasing by a factor of about 1.9 (within 5%) for a pressure change of 2000 atm."
- Observed K_m(2000 atm)/K_m(1 atm) from the printed Table II K_m rows:
  MgSO4 1.94 (15°), 1.87 (20°), 1.81 (25°); CaSO4 2.08 (10°), 2.09 (15°), 2.09 (20°),
  2.07 (25°), 2.00 (30°); CoSO4 1.93 (15°), 2.06 (25°); NiSO4 1.90 (15°), 2.10 (25°).
  Range 1.81–2.10 (mean 1.99), i.e., the printed ratios scatter by ~±8 % about 1.95, wider
  than the stated "within 5%" of 1.9.
- ΔV̄⁰ at 1 atm (Table III), cm³-mole⁻¹, pressure dependent (ΔK̄⁰ = 18.3–37.2 ×10⁻⁴
  cm³-mole⁻¹-atm⁻¹): **MgSO4 −10.8/−9.3/−9.0 (15/20/25 °C); CaSO4 −11.6/−11.6/−11.7/−11.7/
  −12.0 (10/15/20/25/30 °C); CoSO4 −10.5/−11.5 (15/25 °C); NiSO4 −11.1/−11.6 (15/25 °C)**.
  Conclusion (p. 327) states the atmospheric-pressure range as "−8 to 12 cm³-mole⁻¹" (sic:
  the minus sign on 12 did not print, and Table III actually spans −9.0 to −12.0) and ΔK̄⁰
  "from 19 to 36 × 10⁻⁴" (Table III: 18.3–37.2).
- K_m at 25 °C, 1 atm: MgSO4 0.0062, CaSO4 0.0045, NiSO4 0.0051, CoSO4 0.0054 moles-kg⁻¹
  (lit. comparisons on p. 320).
- Λ₀ (FHFP) lower than √c-extrapolation literature values: CaSO4 25 °C 138.14 vs 139.5;
  MgSO4 25 °C 132.4 vs 133.0 (p. 322).
- CaSO4 K_m(T) fits (p. 321): T ln K_m = −13160 + 82.74 T − 0.1474 T² (this work + Ainsworth,
  std. error 1.4×10⁻⁵, maximum in K_m between 25 and 30 °C); T ln K_m = −2050 + 11.48 T
  − 0.03328 T² (Ainsworth + Bell & George, std. error ±3×10⁻⁵).

### Cross-source anchor: MgSO4 ΔV̄⁰ vs Fisher (1962)

This paper, 25 °C, 1 atm: **ΔV̄⁰(MgSO4) = −9.0 cm³-mole⁻¹** (pressure dependent, −5.3 at
2000 atm). Fisher (1962), carried in `fisher_1962_mgso4_25C.csv` and quoted on our sulfate
figure: **−7.3 ± 0.4 cm³-mole⁻¹** (pressure independent). The 1979 paper itself makes the
comparison (p. 321): "Our value of ΔV° for MgSO4 at 25°C and at atmospheric pressure
(−9.0 cm³-mole⁻¹) differs from earlier work⁽⁴⁾ (−7.3 cm³-mole⁻¹) and that of Inada et al.⁽³⁰⁾
(−7.7 cm³-mole⁻¹). In this work ΔV° shows a pressure dependence whereas the other values are
treated as pressure independent."

## Table V summary (not transcribed as CSV — multistate model input parameters)

Parameters of the multistate models used in Table IV (journal p. 326; K₁₂×10³, K₂₃, K₃₄
dimensionless; ΔV̄ᵢⱼ in cm³-mole⁻¹; ref letters as in Table IV):

| Salt | Ref | K₁₂×10³ | K₂₃ | K₃₄ | ΔV̄₁₂ | ΔV̄₂₃ | ΔV̄₃₄ |
|---|---|---|---|---|---|---|---|
| MgSO4 | c | 24 | 0.50 | 7.5 | 0 | −14 | −3 |
| MgSO4 | d | 40 | 1.00 | 9.0 | 0 | −18 | −3 |
| MgSO4 | e | 25 | 0.31 | 2.5 | −14 | +13 | −5 |
| MgSO4 | f | 20 | 0.51 | 5.8 | 0 | −10 | −3 |
| MgSO4 | g | 27 | 0.50 | 5.6 | −7 | +3 | −5 |
| MnSO4 | e | 25 | 0.77 | 1.1 | −14 | +14 | −9 |
| MnSO4 | i | 12.2 | 1.00 | N/A | −9 | −2 | N/A |
| CoSO4 | e | 25 | 0.61 | 3.0 | −15 | +15 | −10 |
| NiSO4 | e | 25 | 0.24 | 3.6 | −18 | +14 | −7 |

## Flagged misprints / ambiguities (transcribed as printed and noted, except where stated)

1. **Table II, MgSO4 15 °C, Λ₀ row at 1250 atm: printed "(197.45)"** — confirmed printed at
   900 dpi (clear 9, unlike the 0 of the neighboring "(107.26)"). Certainly a misprint for
   ~107.45 (trend 107.45 at 1000 → 107.26 at 1500). Transcribed as printed, flagged.
2. **Table II, MgSO4 20 °C, c₀ = 100.4×10⁻⁴, 1000 atm: printed 76.91** — suspected misprint
   for ~75.9 (series otherwise smooth: 74.95 → [76.91] → 76.83 → 77.44). As printed, flagged.
3. **Table II, CoSO4 25 °C, last concentration printed "10.40"** — certainly a misprint for
   ~104.0×10⁻⁴ M (series otherwise ordered; cf. CoSO4 15 °C 104.2). As printed, flagged.
4. **Table II, NiSO4 15 °C, last concentration printed "10.03"** — same misprint type, for
   ~100.3×10⁻⁴ M. As printed, flagged.
5. **Table II, NiSO4 15 °C, c₀ = 2.165×10⁻⁴, 1500 atm:** the scan glyph reads "191.26" even at
   900 dpi, which is physically impossible (Λ₀ = 108.95). Stored AS PRINTED, **191.26**, per house rule (transcribe as printed, flag misprints); certainly a misprint for 101.26 (neighbors
   101.21/101.20); the certain correction is given in the CSV note column. Every stored value
   in the CSVs is now the literal glyph reading.
6. **Table II, NiSO4 15 °C, c₀ = 20.02×10⁻⁴, 1500 atm: printed 86.21** (900-dpi zoom: second
   digit 6, not 7) — off-trend (86.71 at 1250, 87.43 at 1750; expected ~87.2); possible
   misprint. As printed, flagged.
7. **Table II, NiSO4 25 °C, c₀ = 4.082×10⁻⁴ row is non-monotonic as printed** (121.07 at 1250
   above both neighbors; 119.75 at 1750 below 120.09 at 2000). Both re-reads agree. As
   printed, row flagged.
8. **Table II, CaSO4 25 °C, c₀ = 6.600×10⁻⁴, 2000 atm: 120.35** — 1750→2000 drop (0.12)
   smaller than adjacent rows (~0.3–0.5). As printed, mild flag.
9. **Table II, MgSO4 25 °C fit:** the linear-term exponent printed as "10 4P" (superscript
   minus lost in the scan); 10⁻⁴ is certain — the fit then reproduces the printed K_m row to
   ≤1×10⁻⁴, as in every other block.
10. **Table III footnote a omits the 1/RT factor:** printed
    "2.303 log{K_m(P)/K_m(1)} = −ΔV̄°(P−1) + 0.5ΔK̄°(P−1)²", dimensionally inconsistent with
    eq. (5) (∂ln K_m/∂P = −ΔV̄°/RT); dividing the right side by RT (24465 cm³-atm-mol⁻¹ at
    25 °C) reproduces the Table II K_m(P) rows.
11. **Table III CaSO4 20 °C ΔV̄⁰ = −11.7 vs Table II block value −11.6 at 1 atm** (the fit
    coefficients give −11.61): a rounding-level internal inconsistency between the two tables.
12. **Table I η column:** head reads "η, cP" but the values (0.008937 at 1 atm, 25 °C) are
    1/100 of water's viscosity in cP (0.8937) — evidently poise. Transcribed as printed,
    flagged in the CSV header.
13. Conclusion p. 327 prints the ΔV̄⁰ range as "−8 to 12 cm³-mole⁻¹" (missing minus on 12;
    also −8 understates Table III's minimum magnitude of 9.0) and ΔK̄⁰ "from 19 to 36 × 10⁻⁴"
    while Table III spans 18.3–37.2.
14. **Table IV, MgSO4 row a, K_m×10³ at 1000 atm: printed 8.8** (confirmed by zoom) but
    Table II MgSO4 25 °C gives K_m(1000) = 0.0086 and the printed quadratic fit gives 8.6:
    internal inconsistency, probable misprint for 8.6. As printed, flagged in the CSV.

## Verification

- Every transcribed table was independently re-read from fresh renders at a second dpi
  (Table II: 600 then 450 dpi quadrants; Tables I/III/IV/V: 500 dpi after the 300-dpi survey),
  with 900-dpi zooms on all ambiguous cells. **One mismatch between the two passes** (NiSO4
  15 °C, 20.02×10⁻⁴ at 1500 atm: 87.21 vs 86.21) was resolved by the 900-dpi zoom to the
  printed 86.21 (flag 6 above). All other ~1430 numeric values agreed between passes.
- Internal checks, all passing:
  - For **all 12 blocks** the printed quadratic log K_m fit reproduces the printed K_m row to
    ≤2 in the last digit (max |fit − printed| = 1.6×10⁻⁴, CaSO4 15 °C) — validating the K_m
    rows and every fit coefficient (including the three scan-degraded ones).
  - ΔV̄⁰(1) = −2.303·RT·(a1 − 2·a2) and ΔK̄⁰ = 2.303·RT·2·a2 computed from the Table II fit
    coefficients reproduce Table III for all 12 rows to the printed precision (worst 0.09
    cm³/mol on ΔV̄⁰; ≤0.1×10⁻⁴ on ΔK̄⁰, except the −11.6/−11.7 CaSO4 20 °C case of flag 11).
  - Table II 1-atm K_m and ΔV̄⁰ equal Table III in all 12 rows (modulo flag 11).
  - Table IV rows "a" (this paper) equal Table II/III at 1, 1000, 2000 atm for CoSO4 and
    NiSO4 at 25 °C, and for MgSO4 at 1 and 2000 atm; the one exception is flag 14.
  - K_m(2000)/K_m(1) ratios computed above against the paper's ×1.9 claim.
  - Replicate-concentration smoothness of the Λ matrices was used as the misprint screen
    (flags 1–8); no other outliers found.
