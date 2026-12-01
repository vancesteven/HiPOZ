# Horne & Johnson (1966) — transcription notes

**Citation:** Horne, R. A. and Johnson, D. S. (1966), "The Electrical Conductivity and the
Structure of Aqueous Magnesium Sulfate Solutions in the −2°-to-+12°C Range",
*J. Chem. Phys.* **44**(8), 2946–2950. doi:10.1063/1.1727159.

**Source file:** `papers/horne1966electrical.pdf` (5-page scan, text layer only on p. 1).
**The PDF is complete:** its five pages are journal pages **2946–2950** in order (verified
against page-header renders by the main session, 2026-12-01; p. 2946 opens with the tail of
Musher & Salem and then the Horne & Johnson title/abstract). An earlier draft of these notes
claimed pp. 2946–2947 were missing — that was an artifact of a scratchpad render collision
between concurrent transcription agents (renders of `papers/horne1964electrical.pdf` were
mistaken for this file's pages 1–2) and has been corrected throughout.

## Table / figure inventory

| Item | Journal page | PDF page | Contents | Transcribed? |
|---|---|---|---|---|
| Table I | 2948 | 3 | Equivalent electrical conductivity of aqueous MgSO4: Temp (°C), k (Ω⁻¹·cm⁻¹), C (M), Λ (cm²·Ω⁻¹·equiv⁻¹) for 0.001012 M (13 rows), 0.010124 M (46 rows), 0.10124 M (39 rows) | **Yes** → `horne_johnson_1966_mgso4_conductivity.csv` (98 rows) |
| Fig. 1 | 2947 | 2 | Relative viscosity η/η° at 25 °C vs electrolyte concentration for 23 electrolytes (literature values, not their data) | No — literature compilation, not their measurements |
| Fig. 2 | 2949 | 4 | Activation energy Ea (kcal/mol) vs T for the three MgSO4 concentrations, plus literature 0.1 M KCl, 5‰-Cl seawater, and viscous-flow curves | No — derived from Table I via Arrhenius fits of smoothed Λ(T); primary data are in Table I |
| Fig. 3 | 2950 | 5 | Ea vs concentration at 0, 5, 10 °C, read off Fig. 2 | No — doubly derived |

The primary conductance-vs-temperature data are fully carried by Table I, so nothing was
digitized from figures (no `evidence_class = digitized` rows exist; every CSV row is a direct
table transcription).

## What the columns are

- **k (Ω⁻¹·cm⁻¹)** is the **specific conductance (absolute conductivity)** of the solution —
  *not* a raw cell-dependent conductance. Units as published (Ω⁻¹ cm⁻¹ = S/cm).
- **C (M)** is the molar concentration **corrected for the partial dissociation of MgSO4**
  (free Mg²⁺/SO4²⁻ after removing the ion-paired fraction); it varies along each run (grows
  as T falls, i.e. dissociation increases toward low T). The stoichiometric concentration of
  each run is only in the block heading (0.001012, 0.010124, 0.10124 M), kept in
  `conc_label_molL`.
- **Λ (cm²·Ω⁻¹·equiv⁻¹)** is the equivalent conductance based on the corrected C:
  every row satisfies Λ = 1000·k/(2C) to within rounding of C (checked programmatically).
  The paper (p. 2949) distinguishes this corrected Λ from the uncorrected Λ′ based on the
  stoichiometric concentration; Table I tabulates the corrected quantity.

**Absolute conductivity is directly recoverable:** use the k column as is (S/cm), with the
block label as the nominal MgSO4 molarity. No cell constant is needed by the reader.

## Cell constant / calibration / accuracy (from pp. 2946–2947, read by the main session)

- **Cell:** capillary type with electrodes "consisting of snarls of platinized platinum
  wires", **cell constant κ = 56.088 cm⁻¹**; measurements at **1000 cps** (p. 2946–2947).
  The conductivity bridge is "described earlier" (ref. 7: Horne & Frysinger, *J. Geophys.
  Res.* **68**, 1967 (1963)).
- **Solutions:** Mallinckrodt AR-grade MgSO4 in deionized water (p. 2947).
- **Reduction chain (p. 2947):** k = κ/R with R corrected for lead resistance (Eq. 2);
  uncorrected Λ′ = 1000k/2C′ (Eq. 3, C′ = stoichiometric concentration, not tabulated);
  corrected Λ = 1000k/2C (Eq. 4) with C from successive approximation of
  Q = C²/(C′ − C) (Eq. 5) using the Nair & Nancollas (1958) MgSO4 association constant
  and Davies-equation activity coefficients (A = 0.49 at 0 °C, 0.50 at 20 °C).
- **Boldface rows explained (p. 2947):** "Examples of measurements clustered about a given
  temperature are also shown in Table I (the boldface values) in order to exhibit the
  reproducibility of the measurements" — i.e. the bold rows are replicate clusters, and
  their spread (e.g. Λ = 61.69–61.75 at ~5.82 °C, 0.01%-level in k) is the reproducibility.
- **Coverage note (p. 2947):** Table I holds "only about one-fifth of the total number of
  measurements made".
- **25 °C checks (pp. 2947–2948):** agreement with ICT, Dunsmore & James, Calvert et al.
  good at low concentration; at higher concentration their values agree with Calvert et al.
  and Fisher but are **11–12% lower than the ICT values**.
- The only printed uncertainty for derived quantities is Ea "estimated not to exceed ±5%"
  (p. 2949). The MgSO4 runs extend metastably (supercooled) below the small freezing-point
  depression of these dilute solutions.

## Published anomalies (transcribed as printed, flagged in the `note` column)

1. **0.010124 M, T = 13.300 °C:** k printed `0.0001246` — an order of magnitude low
   (neighbors ~0.00123); C and Λ imply k ≈ 0.001236. Clear misprint (extra zero, and the
   mantissa also disagrees: 0.001246 would give Λ = 79.57, not the printed 78.93).
2. **0.010124 M, T = −1.138 °C:** C printed `0.00810`; k and Λ imply C ≈ 0.00856, and the
   trend of neighboring rows supports 0.00856. Misprint.
3. **0.001012 M, T = 6.982 °C:** k = 0.0001604 and Λ = 84.24 are mutually consistent, but
   both sit *below* the 6.600 °C and 5.409 °C rows — the row breaks monotonicity. Either T
   or (k, Λ) is misprinted in the original; not correctable from the table alone.
4. **0.10124 M, T = 14.123 °C:** printed Λ = 65.58, but k and C are identical to the
   14.193 °C row (Λ = 65.68). One of the four digits differs in the authors' worksheet.
5. **0.10124 M, T = 5.720 °C:** printed Λ = 49.58 vs 49.67 computed; consistent instead
   with C = 0.0660.
6. **Bold rows** (0.010124 M: nine rows at 5.810–5.843 °C; 0.10124 M: four rows at
   6.743–6.745 °C) are replicate clusters shown "to exhibit the reproducibility of the
   measurements" (p. 2947). In the nine bold 0.010124 M rows the printed C = 0.00820 while
   k and Λ uniformly imply 0.00821 (0.13% offset) — a rounding/typesetting quirk, confirmed
   as printed at 900 dpi.

No reading of a digit remained ambiguous after 900-dpi zooms; all flags above are
inconsistencies internal to the published table.

## Verification method

Full page rendered at 200 dpi (first read), each concentration block re-rendered as
separate 600-dpi crops and every value re-read, and every discrepant or suspicious cell
re-rendered at 900 dpi. Independent arithmetic check Λ = 1000·k/(2C) applied to all 98 rows
(script run 2026-12-01); the only failures are the flagged items above and the uniform bold-row
rounding offset. Transcription: Claude Code, 2026-12-01. Not signed off by a human.

## Relevance to the HiPOZ 1-bar benchtop MgSO4 data

- Horne & Johnson cover **0.001–0.1 M** (≈ 0.001–0.1 mol/kg at these dilutions), i.e. they
  overlap only the *bottom* of the lab's benchtop range (0.025–1 mol/kg): the 0.10124 M run
  is directly comparable to the 0.1 mol/kg benchtop solutions (molarity→molality correction
  ≈ +0.2% in concentration at 0.1 M, negligible against measurement scatter); the 0.025 and
  0.05 mol/kg benchtop points can be checked against an interpolation between their 0.01 and
  0.1 M runs; 0.3–1 mol/kg has no counterpart here.
- Temperature overlap is **−2.3 to +14.2 °C** (max depth −2.28 °C at 0.1 M), against the
  benchtop +25 to −10 °C: the comparison window is roughly −2 to +14 °C. Horne & Johnson
  report many closely spaced T points per concentration (their T resolution ~0.01 °C, with
  supercooled points below 0 °C), making them a good smooth-curve reference in that window.
- Compare on **k (S/cm) vs T** directly — no unit conversion beyond S/cm = Ω⁻¹ cm⁻¹. For
  McCleskey-model comparisons note that their Λ uses the ion-pairing-corrected C, not the
  stoichiometric molality: recompute Λ′ = 1000·k/(2·c_stoich) if an uncorrected equivalent
  conductance is wanted.
- Context from the text: their k values agreed with Calvert et al. (1958) and Fisher (1962)
  but were **11–12% lower than the International Critical Tables** values — worth remembering
  when stacking literature curves.
- The C column is itself a dataset: it encodes their MgSO4 association constant vs T
  (dissociation increasing toward low T), relatable to the Fisher (1962) pressure-dependence
  data already transcribed in `fisher_1962_kcl_25C.csv`.
