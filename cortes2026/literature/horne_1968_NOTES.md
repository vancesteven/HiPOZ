# Horne, Johnson & Young (1968) — survey notes

**Citation:** Horne, R. A., Johnson, D. S., and Young, R. P. (1968), "The Electrical
Conductivity of 0.10 M Potassium Chloride Water-Alcohol Solutions under Hydrostatic
Pressure", *J. Phys. Chem.* **72**(3), 866-875 (received July 20, 1967).
Source file: `papers/horne1968electrical.pdf` (10 PDF pages; journal pages 866-875).
Surveyed by Claude Code, 2026-12-01, by rendering every page at 150 dpi (PyMuPDF)
and cross-checking against the OCR text layer.

PDF page 1 (journal p. 866) opens with the tail of an unrelated article (its
"Table III/IV/V" references belong to that article, not this one); the Horne
et al. title and abstract begin mid-page.

## Verdict: NO data tables anywhere in the paper — nothing to transcribe

The paper presents **all** of its data graphically, in Figures 1-23. There is not a
single numbered data table in the article (the only "Table" mentions in the PDF text
layer are on p. 866 and belong to the preceding, unrelated article). Consequently
there are no pure-aqueous data rows to transcribe, and **no CSV was created**.

## Figure inventory (complete)

| Fig. | Journal p. | PDF p. (0-based) | Contents | Contains x_alcohol = 0.0? |
|------|-----------|------------------|----------|---------------------------|
| 1 | 868 | 2 | kappa vs T (0-24 C), 1 atm, water-methanol, x = 0.00-0.25 | Yes — dashed "1.00 H2O - 0.00 CH3OH" curve |
| 2 | 868 | 2 | kappa vs mole fraction methanol at 1 atm (5, 10, 25 C), with literature comparison | Yes — x = 0 endpoints |
| 3 | 868 | 2 | kappa_P/kappa_1atm vs P, x_MeOH = 0.05, five T (1.99-20.02 C) | No |
| 4 | 869 | 3 | kappa_P/kappa_1atm vs P, x_MeOH = 0.10, seven T; plus a dashed pure-water curve at 24.94 C **replotted from Horne & Courant, J. Chem. Soc. 1964, 3548** | Only the replotted 1964 curve |
| 5 | 869 | 3 | kappa_P/kappa_1atm vs P, x_MeOH = 0.15 (3.89, 6.06, 20.00 C) | No |
| 6 | 869 | 3 | kappa_P/kappa_1atm vs P, x_MeOH = 0.20 (-0.762 to 21.577 C) | No |
| 7 | 869 | 3 | kappa_P/kappa_1atm vs P, x_MeOH = 0.25 (5.91, 9.83 C) | No |
| 8 | 870 | 4 | Summary cross-plot: kappa_P/kappa_1atm vs P at 5 and 20 C for x_MeOH = 0.00-0.40 | Yes — "0.00" curves at 5 and 20 C (cross-plot, graphical only) |
| 9 | 870 | 4 | (kappa_P/kappa_1atm)_max vs mole fraction methanol (5, 20 C) | Endpoint only |
| 10 | 871 | 5 | E_a vs P in x_MeOH = 0.2 (0-15 C) | No |
| 11 | 871 | 5 | kappa vs T at 1 atm, water-ethanol, x = 0.00, 0.10, 0.20 | Yes — dashed "1.00 H2O - 0.00 C2H5OH" curve (same pure-water kappa(T) as Fig. 1) |
| 12 | 871 | 5 | kappa vs mole fraction ethanol at 1 atm (5, 10, 25 C), with literature comparison | Yes — x = 0 endpoints |
| 13 | 871 | 5 | kappa_P/kappa_1atm vs P, x_EtOH = 0.10, six T | No |
| 14 | 872 | 6 | kappa_P/kappa_1atm vs P, x_EtOH = 0.20, four T | No |
| 15 | 872 | 6 | E_a vs P, x_EtOH = 0.10 and 0.20 | No |
| 16 | 873 | 7 | kappa vs T at 1 atm, water-1-propanol, x = 0.00-0.20 | Yes — dashed "1.00 H2O - 0.00 C3H7OH" curve |
| 17 | 873 | 7 | kappa vs mole fraction 1-propanol at 1 atm (5, 10 C) | Yes — x = 0 endpoints |
| 18 | 873 | 7 | kappa_P/kappa_1atm vs P, x_PrOH = 0.05, five T | No |
| 19 | 873 | 7 | kappa_P/kappa_1atm vs P, x_PrOH = 0.10, five T | No |
| 20 | 874 | 8 | kappa_P/kappa_1atm vs P, x_PrOH = 0.15, five T | No |
| 21 | 874 | 8 | kappa_P/kappa_1atm vs P, x_PrOH = 0.20, four T | No |
| 22 | 874 | 8 | kappa and E_a at 10 C, 1 atm vs number of alcohol carbons (HOH, MeOH, EtOH, PrOH) at x = 0.10 | HOH point only |
| 23 | 874 | 8 | kappa_P/kappa_1atm vs P at 5 C for x = 0.10 of each alcohol (normalized to aqueous) | Implicitly (normalization) |

## Pure-aqueous (x_alcohol = 0.0) content — graphical only

- **kappa(T) at 1 atm, 0.10 M KCl in pure water, ~0-24 C:** shown as the dashed
  reference curve in Figures 1, 11, and 16 (same curve replotted). No numbers given.
- **kappa_P/kappa_1atm for pure water at 5 and 20 C, 1 atm-4000 kg/cm2:** the
  "0.00" curves in the Figure 8 cross-plot. Graphical only; these would have to be
  digitized, which is outside the scope of a table transcription.
- **Pure-water pressure run at 24.35 C:** the text (p. 870) states this curve is
  **"not shown"**; it is described only qualitatively — in good agreement with
  Horne & Courant (1964), present results about 0.38% higher at the maximum
  (~2000 kg/cm2). The Figure 4 dashed pure-water curve at 24.94 C is explicitly a
  replot of Horne & Courant, *J. Chem. Soc.*, 3548 (1964), not new data.

## What was transcribed / skipped

- **Transcribed: nothing.** No tables exist; no CSV was created.
- **Deliberately skipped (out of scope):** all alcohol-containing series —
  0.10 M KCl in methanol-water (x = 0.05-0.40, Figs. 1-10), ethanol-water
  (x = 0.10, 0.20, Figs. 11-15), and 1-propanol-water (x = 0.005-0.20,
  Figs. 16-21), plus the comparative Figures 22-23. All graphical in any case.

## Relation to Horne & Young 1967 (J. Phys. Chem. 71, 3824; 0.03-4.0 M aqueous KCl)

This paper is an **independent measurement campaign** (mixed-solvent cell with a
silicone/rubber diaphragm barrier; alcohol systems), not a re-publication of the
1967 aqueous dataset. However, for *aqueous* KCl it **adds nothing tabulated**:
its only new pure-water results (the 1-atm kappa(T) curve and the Figure 8
x = 0.00 pressure curves at 5 and 20 C, plus the unshown 24.35 C run) are
presented graphically or not at all, and its 24.94 C pressure reference curve is
taken from the earlier Horne & Courant 1964 paper. Anyone wanting numerical
aqueous 0.1 M KCl P-T conductance should use Horne & Young 1967 and
Horne & Courant 1964 instead; this 1968 paper is useful only as a qualitative
cross-check (agreement to ~0.4% with Horne & Courant at 24.35 C) or as a source
for curve digitization.

## Quantities, units, claimed accuracy

- Quantity: specific conductance kappa (labeled "Specific Conductance",
  ohm^-1 cm^-1) and relative specific conductance kappa_P/kappa_1atm
  (dimensionless); Arrhenius activation energy E_a (kcal/mol), from
  E_a = (log kappa_2 - log kappa_1) * 4.576 * T_2 T_1 / Delta_T over 2 C intervals.
- Pressure in kg/cm2 (figures variously labeled kg/cm2, kgm/cm2, and lbs/in2 with
  dual axes); temperature in C; concentration 0.10 M KCl.
- Apparatus: capillary conductivity cell under hydrostatic pressure (ref. 15,
  Horne & Frysinger 1963); solutions isolated from hydraulic fluid by a Union
  Carbide L-45 silicone and/or rubber diaphragm after early erratic results were
  traced to alcohol extraction by the fluid.
- **No explicit accuracy or error figures are claimed anywhere in the paper**; the
  only quantitative quality statement is the ~0.38% agreement with Horne &
  Courant 1964 for pure water at ~2000 kg/cm2.
