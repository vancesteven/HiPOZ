# Horne & Young (1967) — transcription notes

**Citation:** Horne, R. A. and Young, R. P. (1967), "The Electrical Conductivity of
Aqueous 0.03 to 4.0 M Potassium Chloride Solutions under Hydrostatic Pressure",
*J. Phys. Chem.* **71**(12), 3824–3832 (received April 5, 1967). Arthur D. Little, Inc.,
Cambridge, MA; supported by the Office of Naval Research.

**Source file:** `papers/horne1967electrical.pdf` — 9 PDF pages = journal pages
3824–3832, complete. Surveyed from page images rendered at 150 dpi (full pages) and
400 dpi (figure crops), with the PDF's OCR text layer used only as a cross-check.
Transcribed by Claude Code, 2026-12-01. Not signed off.

## The central fact: this paper has NO data tables

The paper contains **zero numbered tables**. Every datum — the lab-measured KCl
conductances and the literature comparisons — is presented only as curves with plotted
points in Figures 1–15. The text-layer search for "Table" over all nine pages confirms
none exist. Consequently there are no value transcriptions to make; transcribing the
measurements would require **graphical digitization** of the figures (plot-axis
calibration + point picking), which is a different task with different error properties
and was not performed here.

What *was* transcribed is `horne_young_1967_series_inventory.csv`: one row per
measurement series (curve), from the printed curve labels, captions, and axis labels.
Row count: 68 (5 series Fig 1; 8 Fig 2; 8 Fig 3; 7 Fig 4; 8 Fig 5; 9 + 1 literature
Fig 6; 4 Fig 10; 5 KCl + 6 literature Fig 11; 4 Fig 14; 3 Fig 15). Every entry was
read twice, at 150 dpi full-page and again at 400 dpi crops ("checked by re-reading").

## Figure inventory

| Fig | Journal p. | PDF p. | Contents |
|----|----|----|----|
| 1 | 3825 | 2 | Equivalent conductance vs T (−5 to 25 °C) at 1 atm; 0.03, 0.10, 0.30, 1.00, 3.00 M KCl; ICT and Jones & Bradshaw (1933) points for comparison |
| 2 | 3826 | 3 | K_P/K_1atm vs P to 4500 kg/cm², 0.03 M KCl, 8 isotherms 0.39–25.20 °C |
| 3 | 3826 | 3 | same, 0.10 M KCl, 8 isotherms 0.01–24.96 °C |
| 4 | 3827 | 4 | same, 0.30 M KCl, 7 isotherms 0.21–24.75 °C |
| 5 | 3827 | 4 | same to 4000 kg/cm², 1.00 M KCl, 8 isotherms 0.22–18.11 °C |
| 6 | 3827 | 4 | same, 3.00 M KCl, 9 isotherms −7.77 to +19.84 °C; Körber (1909) 20 °C dashed |
| 7 | 3828 | 5 | (V₁/V_P)(η₁/η_P) of pure water and sea water vs P (derived, literature data) |
| 8 | 3828 | 5 | K_P/K₁ at 2000 kg/cm² vs concentration at 0 and 20 °C (cross-plot of Figs 2–6) |
| 9 | 3828 | 5 | (K_P/K_1atm)_max vs T for 0.30, 1.00, 3.00 M (cross-plot) |
| 10 | 3828 | 5 | K_P/K_1atm vs P near 2 °C for 0.10/0.30/1.00/3.00 M (replots of Figs 3–6) |
| 11 | 3829 | 6 | K_P/K_1atm vs P in the 15–30° range; **only appearance of 2.00 M (19.92 °C) and 4.00 M (19.89 °C) KCl**; plus 1.00 M 18.114° (sic), 3.00 M 14.91°, 0.30 M 24.74°, and literature NaCl/dilute-KCl curves (Adams & Hall 1931 as R_1atm/R_P; Zisman 1932) |
| 12 | 3830 | 7 | (K_P/K_1atm)_max vs concentration, near 2° and near 20° (cross-plot) |
| 13 | 3830 | 7 | P_max (pressure of the conductance maximum) vs concentration, KCl and NaCl (cross-plot; P_max runs ≈2500 → ≈1500 kg/cm² from 0 to 4 M) |
| 14 | 3831 | 8 | Arrhenius activation energy E_a vs P at 19 °C, 0.03/0.10/1.00/3.00 M (±0.1 kcal/mole error bar printed) |
| 15 | 3831 | 8 | E_a vs P for 0.10 M at 7, 13, 19 °C |

Figures 7–9, 12, 13 contain no primary measurements (products of literature data, or
cross-plots of Figures 2–6/10–11) and were inventoried only in the table above.

## Units as published (nothing converted)

- Pressure: **kg/cm²** (axes printed "kgm/cm²", Fig 11 axis "kg/cm²"); 1 atm is the
  reference state. (1 kg/cm² = 0.0980665 MPa — noted for context only, no conversion
  applied anywhere.)
- Conductivity data: **relative specific conductance K_P/K_1atm**, a dimensionless
  ratio = 1 at 1 atm. The paper reports *no absolute conductivities under pressure*;
  the authors state that absolute values are obtained by converting the 1-atm
  equivalent conductances of Figure 1 to specific conductances and multiplying by the
  ratios of Figures 2–6 (a volume correction is additionally needed for absolute
  *equivalent* conductances).
- Figure 1 y axis: equivalent conductance, printed "ohm⁻¹ cm⁻¹" (sic — conventionally
  ohm⁻¹ cm² equiv⁻¹; recorded as printed).
- Fig 11 curves C–G: relative resistance reciprocal **R_1atm/R_P** (Adams & Hall data).
- E_a: kcal/mole.
- Concentrations: mol/L (M) for this work; Adams & Hall comparisons in mol/kg (m),
  Zisman in normality (N).

## Experimental details relevant for comparison

- **Cell:** capillary-type conductivity cell; apparatus and procedures "described
  previously" in ref 20 (Horne & Frysinger, *J. Geophys. Res.* **68**, 1967 (1963)) —
  no further cell, electrode, frequency, or calibration details are given in this paper.
- **Calibration standard:** none stated here (ratios are self-referenced to each run's
  1-atm value, so no cell constant enters K_P/K_1atm).
- **Claimed accuracy:** no explicit uncertainty is quoted for the conductance ratios.
  The only printed error estimate is ±0.1 kcal/mole on E_a (Fig 14). Temperatures are
  quoted to 0.01 °C. Agreement of Fig 1 with ICT / Jones & Bradshaw is called
  "satisfactory"; agreement with Körber (1909) at 3.0 M is "only fair".
- **Temperature control:** not described in this paper (presumably in ref 20).
  Isotherm temperatures are irregular (e.g. 0.39, 1.34, 4.13 °C …), i.e. measured bath
  temperatures rather than set points.
- **Values are ratios**, κ_P/κ_1atm, not absolute conductivities.

## Noteworthy

- **Conductivity maximum vs pressure:** every KCl isotherm ≥ ~0 °C shows a maximum in
  K_P/K_1atm at ≈2000–2500 kg/cm² (≈200–245 MPa). Both the height of the maximum and
  P_max decrease with increasing concentration and with increasing temperature
  (Figs 9, 12, 13); P_max falls from ≈2500 to ≈1500 kg/cm² between 0 and 4 M (Fig 13).
  Largest effect: ~+17% (0.10 M, 0.01 °C); smallest: ~+3% (3 M, ~20 °C).
- (K_P/K_1atm)_max extrapolates to unity between 4 and 6 M at ~20 °C — near the KCl
  saturation concentration.
- E_a of conduction has a *minimum* at 2000–3000 kg/cm².
- The 3.00 M data extend to −7.77 °C (sub-zero measurements under pressure).
- Figure 11's "18.114°" appears to be a misprint of the 18.11 °C series of Fig 5;
  small label discrepancies likewise exist between replots (Fig 10's 3.00 M "1.76 °C"
  vs Fig 6's "1.65 °C"; Fig 11's 0.30 M "24.74°" vs Fig 4's "24.75 °C"). Recorded as
  printed in the inventory CSV, with notes.

## Relevance to the HiPOZ 0.7 mol/kg KCl isotherms

The lab's comparable data (~0.7 mol/kg KCl σ(P) at 2–25 °C to ~700 MPa) are bracketed
by Horne & Young's **0.30 M and 1.00 M** series; the **1.00 M set (Fig 5: 8 isotherms
0.22–18.11 °C to 4000 kg/cm² ≈ 392 MPa)** is the closest single series, with the
1.00 M/2.57 °C replot in Fig 10 and 1.00 M/18.114° (A) in Fig 11. Note the pressure
ceiling, ≈4000–4500 kg/cm² (≈390–440 MPa), is well below the lab's ~700 MPa, and the
quantities are ratios, so an absolute comparison requires anchoring to 1-atm σ (their
Fig 1 or an external 1-atm model).

## Not transcribed, and why

- All conductance/E_a **values**: not tabulated anywhere in the paper; figure-only.
  Graphical digitization was out of scope for a table-transcription pass and should be
  done (if wanted) with axis-calibrated point picking on the 400 dpi crops, starting
  with Figs 5 and 10 (1.00 M) and Fig 4 (0.30 M).
- Figures 7–9, 12, 13: derived/aggregate or literature-only content.

## Ambiguous / illegible readings

None outstanding: all curve labels were legible at 400 dpi and were read twice. The
items flagged above (18.114°, 1.76 vs 1.65 °C, 24.74 vs 24.75 °C, the "ohm⁻¹ cm⁻¹"
axis unit, and the scan's garbled y-axis endpoints on Fig 6, "0.090"/"1.070" for
0.990/1.070) are printed inconsistencies in the source, not reading uncertainties.

## Digitization (Figs 4, 5, 11)

Added 2026-12-01 (Claude Code), after the inventory pass above. Three figures were
digitized into CSVs; the paper has no tables, so these are graph readings, not
transcriptions. Status: checked by re-reading (independent re-digitization at a
different dpi); **not signed off**.

| File | Figure | Series | Rows |
|---|---|---|---|
| `horne_young_1967_kcl_0p30M_ratio.csv` | Fig 4 (p. 3827, PDF p. 4) | 0.30 M KCl, 7 isotherms 0.21–24.75 °C, 9 stations to ~4470 kg/cm² | 66 (63 assigned + 3 unassigned extra fan circles) |
| `horne_young_1967_kcl_1p00M_ratio.csv` | Fig 5 (p. 3827, PDF p. 4) | 1.00 M KCl, 8 isotherms 0.22–18.11 °C, 8 stations to 4000 kg/cm² | 58 (incl. 4 merged-pair rows, 2 curve samples, 3 unassigned) |
| `horne_young_1967_kcl_fig11_ratio.csv` | Fig 11 (p. 3829, PDF p. 6) | KCl curves I (0.30 M, 24.74°), A (1.00 M, 18.114°), K (2.00 M, 19.92°) | 24 |

Note on figure pages: the running journal page printed above Figs 4–6 is 3827 and
above Fig 11 is 3829 (the inventory table above and some citations say 3826/3828;
the printed page heads were used here).

### Method

Open-circle markers located as enclosed-white-interior centroids on 600-dpi PyMuPDF
renderings; axes calibrated by least-squares fits to detected tick marks (fit
residuals < 8 kg/cm² and < 0.0003 in the ratio on all three figures); curve
assignment by vertical rank per pressure station (the isotherms do not cross), with
every overlap adjudicated by eye on zoomed crops. Independent re-digitization at
450 dpi reproduced every cleanly detected marker (123 across the three figures)
within 18 kg/cm² (Fig 4; ≤2.5 kg/cm² on Figs 5/11) and ≤0.0007 in the ratio.

### Honest-limits summary (details in each CSV header)

- **Fig 4**: marker columns sit ~25–35 kg/cm² left of the round 500-kg/cm² stations
  (drawing property; pressures reported as digitized). The lowest station has 10
  circles for 7 isotherms: 3 assigned confidently, 4 probable (quadratic
  back-extrapolation matched candidates within 3–10 px), 3 extra circles left
  unassigned.
- **Fig 5**: at ~500 kg/cm² the 1.93–5.93 °C curves merge into a solid ink mass —
  3 legible circles there are reported unassigned and 2 are fully illegible. The
  2.57/3.86 and 5.05/5.93 pairs are drawn merged at several stations (single circle
  serving both isotherms; `marker_merged`). 11.12 and 18.11 lack markers at 2500 and
  were curve-sampled at the tick. 4000-station markers sit on the frame line.
- **Fig 11**: only the KCl curves I, A, K transcribed (per the brief); curves B
  (3.00 M) and J (4.00 M, the paper's only 4.00 M data) and the literature curves
  C–H were skipped. K's identity near 3000 kg/cm² was established by line style
  (solid K vs dashed literature F/H). Cross-figure agreement: A vs Fig 5's 18.11 °C
  within 0.0011 everywhere; I vs Fig 4's 24.75 °C within 0.0005 up to 3000 kg/cm²
  but 0.0026–0.0034 higher at 3500–4000 (drafting discrepancy between figures, both
  readings verified).

### Observed maxima (for sanity-checking against the text's +17% → +3% claim)

| Series | (K_P/K_1atm)_max | P_max (kg/cm², as digitized) |
|---|---|---|
| 0.30 M 0.21° | 1.162 | ~2475 |
| 0.30 M 1.76° | 1.153 | ~2475 |
| 0.30 M 5.50° | 1.139 | ~2475 |
| 0.30 M 9.31° | 1.124 | ~2475 |
| 0.30 M 11.11° | 1.118 | ~2475 |
| 0.30 M 17.39° | 1.100 | ~2475 |
| 0.30 M 24.75° | 1.082 | ~2475 |
| 1.00 M 0.22° | 1.127 | ~2490 |
| 1.00 M 1.93° | 1.119 | ~2490 |
| 1.00 M 2.57° | 1.114 | ~2510 |
| 1.00 M 3.86° | 1.112 | ~2515 |
| 1.00 M 5.05/5.93° | 1.106 | ~2515 (merged pair) |
| 1.00 M 11.12° | 1.095 | ~2505 (curve sample) |
| 1.00 M 18.11° | 1.078 | ~2505 (curve sample) |
| 2.00 M 19.92° (Fig 11 K) | 1.056 | ~1985 |
| 0.30 M 24.74° (Fig 11 I) | 1.082 | ~2485 |
| 1.00 M 18.114° (Fig 11 A) | 1.078 | ~2485 |

These bracket the paper's stated range (max ≈ +17% at 0.10 M/0° down to ≈ +3% at
3 M/20°) and show both trends the paper describes: maximum height and P_max fall
with increasing concentration and temperature (P_max ≈ 2500 kg/cm² at 0.30–1.00 M,
≈ 2000 kg/cm² at 2.00 M).

### Relevance to the lab's ~0.7 mol/kg KCl σ(P) isotherms

The 0.30 M and 1.00 M families bracket ~0.7 mol/kg, with temperatures (0.2–24.8 °C)
covering the lab's 2–25 °C. All values are ratios to each run's own 1-atm value, so
an absolute comparison requires anchoring to a 1-atm σ (their Fig 1 or an external
model), and their pressure ceiling (~4000–4500 kg/cm² ≈ 390–440 MPa) is well below
the lab's ~700 MPa.
