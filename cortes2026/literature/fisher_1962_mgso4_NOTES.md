# Fisher (1962) MgSO4 / K2SO4 / MgCl2 / NaCl transcription notes

**Citation:** Fisher, F. H. (1962), "The Effect of Pressure on the Equilibrium of
Magnesium Sulfate", *J. Phys. Chem.* 66(9), 1607–1611, doi:10.1021/j100815a010.
Source scan: `papers/fisher1962.pdf` (5 pages; journal pp. 1607–1611 = PDF pp. 1–5).
Transcribed by Claude Code, 2026-12-01.
**Status: checked by re-reading (independent re-renders at 550–600 dpi, cropped), plus a
numerical cross-check of the Appendix B → Table III chain; not signed off.**

## What was transcribed here vs. what ThermoLit already had

Already ingested (do NOT re-ingest) — `~/src/ThermoLit/data/fisher_1962/` and
`cortes2026/literature/fisher_1962_kcl_25C.csv`:

- Table I, ρ_r column (relative density of water, Dorsey), p. 1608
- Table III, **KCl block** (Λp/Λ1, 4 concentrations)
- Table V, **KCl row** (Λp°)
- Table VIII (0.009999 M KCl, Fisher and Ellis columns)
- Appendix B, **KCl rows** (0.02, 0.002, 0.0005 M raw conductances)
- (ThermoLit notes, not stored there: Appendix A Lp*, Appendix B water row and lead
  resistance — now stored here, see below.)

New in this transcription (`cortes2026/literature/`):

| File | Contents | Rows (data) |
|---|---|---|
| `fisher_1962_mgso4_25C.csv` | Table III MgSO4 block; Table IV Λp; Table V MgSO4 row; Table VI K_m and ΔV̄⁰; Table VII (1−α); Appendix A L1; Appendix B raw (5 series) | 141 |
| `fisher_1962_k2so4_25C.csv` | Table III K2SO4 block; Table V K2SO4 row; Table IX (Fisher + Adams & Hall); Appendix A L1; Appendix B raw (3 series) | 44 |
| `fisher_1962_mgcl2_25C.csv` | Table III MgCl2 block; Table V MgCl2 row; Appendix A L1; Appendix B raw (3 series) | 38 |
| `fisher_1962_nacl_25C.csv` | Table X (0.02 M NaCl, Fisher + Adams & Hall columns) | 6 |
| `fisher_1962_water_cell_constants.csv` | Table I (ε, εT, (εT)^1/2, (εT)^3/2, η; ρ_r omitted as already ingested); Table II (R, E, B, A, å_MgSO4); Appendix A Lp*; Appendix B water row and series lead resistance | 64 |

### Full table/appendix inventory

| Table | Journal p. | PDF p. | Contents | Status |
|---|---|---|---|---|
| I | 1608 | 2 | Water constants vs P (ε, εT, (εT)^1/2, (εT)^3/2, η, ρ_r) | ρ_r in ThermoLit; rest new here |
| II | 1608 | 2 | Conductance/activity equation constants vs P (R, E, B, A, å for MgSO4) | New here |
| III | 1608 | 2 | Λp/Λ1 for MgSO4 (5 conc), K2SO4 (3), MgCl2 (3), KCl (4) | KCl in ThermoLit; rest new here |
| IV | 1609 | 3 | Λp for MgSO4, 5 conc × 5 P | New here |
| V | 1609 | 3 | Λp° for K2SO4, MgCl2, KCl, MgSO4 | KCl row in ThermoLit; rest new here |
| VI | 1609 | 3 | Molal K_m and ΔV̄⁰ for MgSO4 | New here |
| VII | 1609 | 3 | Degree of association (1−α) for MgSO4 | New here |
| VIII | 1609 | 3 | Λpρ_r/Λ1, 0.009999 M KCl, Ellis vs Fisher | In ThermoLit |
| IX | 1609 | 3 | Λpρ_r/Λ1, 0.01 M K2SO4, Adams & Hall vs Fisher | New here |
| X | 1609 | 3 | Λpρ_r/Λ1, 0.02 M NaCl, Adams & Hall vs Fisher | New here |
| App. A | 1610 | 4 | Lp* (Teflon-cell compression) and L1 per salt/conc (no KCl L1 printed) | New here (ThermoLit noted but did not store Lp*) |
| App. B | 1610 | 4 | Raw cell conductances at actual run pressures 1, 478, 985, 1495, 2001 atm; water row; 0.2 Ω lead resistance | KCl rows in ThermoLit; rest new here |
| App. C | 1610–1611 | 4–5 | Notation/formulas only (A, B, E, R definitions; å = 14.28 Å Bjerrum distance; q = 1/2; I = 4cα for the 2-2 salt). No data; captured in CSV headers. | Formulas only |

Pages 1607 (PDF 1) and 1611 (PDF 5) carry no data tables (abstract, eqs. 1–5, end of
Appendix C notation).

## How Fisher's pressure ratios are defined (which corrections are where)

Workflow (Results section, p. 1608, items 1–3):

1. **Water correction:** κ'_salt − κ'_H2O, both raw conductances measured *in the same
   cell at the same pressure* (Appendix B water row).
2. **Cell constant:** κ_p = (κ'_salt − κ'_H2O)·L_p, with L_p = L1 (Appendix A, per
   concentration, cm⁻¹) × Lp* (Appendix A; Teflon compression, 0.995…0.980). Lp* was
   determined by comparing 0.02 M KCl in the Teflon cell with 0.01 M KCl in a glass-bar
   cell, *assuming* Λp/Λ1 for KCl is concentration independent (footnote 19: deviations
   in Table III are within experimental error).
3. **Ratios:** κ_p/κ_1 = Λpρ_r/Λ1 (Tables VIII–X report this quantity). Dividing by ρ_r
   (Table I, Dorsey) gives **Table III = Λp/Λ1**, the equivalent-conductance ratio at
   constant amount of solute (concentration changes with compression; ρ_r converts
   between the specific-conductivity ratio and the equivalent-conductance ratio).

So: **Table III and Table IV already include the water correction, the L1·Lp* cell
constant, AND the ρ_r density correction** (Table IV = Table III × Λ1, with Λ1 from
κ_1·1000/(2·C) for the 2-equiv salts; its 1-atm anchors at the three lowest MgSO4
concentrations come partly from Dunsmore & James — see footnotes a/b). **Appendix B is
fully raw** (only the 0.2 Ω lead correction applied): no water, no cell constant, at the
*actual* run pressures 478/985/1495/2001 atm, whereas Tables III–X are at the nominal
500/1000/1500/2000 atm (author smoothing/plotting in between — the raw chain evaluated at
478 atm sits systematically ~1–3·10⁻³ below the nominal 500-atm Table III×ρ_r value, as
expected).

## Dissociation story in brief

MgSO4 shows ion pairing (MgSO4⁰ ⇌ Mg²⁺ + SO4²⁻). Λ measured / Λ theoretical (eq. 3,
Davies–Otter–Prue, with Debye–Hückel f from eq. 4 and the Table II constants, å varying
inversely with ε) gives α; the molal dissociation constant K_m = mα²f±²/(1−α) (eq. 2,
activity coefficient of the neutral pair taken as 1). K_m **increases with pressure**
(e.g., 0.0047 → 0.0091 at 0.0005 M from 1 to 2000 atm): pressure shifts the equilibrium
toward free ions, i.e., (1−α) drops (Table VII). From ∂ln K_m/∂P = −ΔV̄⁰/RT (eq. 1),
ΔV̄⁰ = −7.3 ± 0.4 cc/mole (Table VI; average of five concentrations). With V̄₂⁰ = −6.4
cc/mole for MgSO4, the partial molal volume of the state that dissociates into ions is
+0.9 ± 0.4 cc/mole. This disagrees by ~2× with Bies's sound-absorption value and with
Eigen–Kurtze–Tamm (−15 to −20 cc/mole); the discrepancy motivates multistate
(Eigen–Tamm) dissociation models. For the 1-bar σ work the practical point: MgSO4
conductivity rises with pressure much faster than KCl/NaCl/MgCl2/K2SO4 because
dissociation increases on top of the mobility effects.

## Claimed accuracy

- Temperature 25 ± 0.05 °C (p. 1608).
- Hamann's estimate, quoted p. 1609: **about ±0.3% in Λp/Λ1** for this type of
  experiment.
- For the 0.0005 M solution at 2000 atm, a ±0.4% conductivity error moves ΔV̄⁰ by ≈1
  cc/mole; the low-concentration data are "not accurate enough" to resolve a
  concentration dependence of ΔV̄⁰ (p. 1609).
- Average deviation from Adams & Hall under 0.4%; from Ellis over 0.6% (p. 1609).
- No pressure accuracy stated; nominal 500–2000 atm vs actual 478–2001 atm (Appendix B).

## Reconstructing absolute σ(P) for MgSO4 from his tables

Chain (do not mix nominal- and actual-pressure rows):

1. From **raw data (Appendix B, actual P)**: σ(P) [mho/cm] =
   (κ'_salt(P) − κ'_H2O(P)) × L1(conc, Appendix A) × Lp*(P, Appendix A), with κ' in the
   printed mho submultiples (mmho/µmho). This is absolute specific conductivity at the
   printed run pressures 1, 478, 985, 1495, 2001 atm.
2. From **the smoothed ratios (nominal P)**: σ(P)/σ(1 atm) = Λp/Λ1 (Table III) × ρ_r
   (Table I); multiply by σ(1 atm) from step 1's 1-atm value (or from Λ1: σ(1 atm) =
   Λ1·2C/1000 with Λ1 from Table IV's 1-atm column and C in mol/L).
3. Equivalently σ(P) = Λp (Table IV) × 2C(P)/1000 with C(P) = C·ρ_r the
   pressure-compressed normality — Table IV is per equivalent (2 equiv/mol for MgSO4).

Caveats: the three lowest-concentration Table IV 1-atm anchors lean on Dunsmore & James
(footnotes a, b); Lp* rests on the KCl concentration-independence assumption; Appendix B
readings drifted ≤0.3% over a run (compare the next-day 1-atm column).

## Flagged / ambiguous readings (transcribed as printed, noted in CSV headers)

1. **Appendix B, 0.02007 M MgCl2, 985 atm: printed "6.6167" mmho** (confirmed at 600
   dpi). Certainly a misprint for 6.167: the series is otherwise monotonic and 6.167
   reproduces Table III×ρ_r at 1000 atm to 6·10⁻⁴, while the printed value is off by
   +0.078.
2. **Appendix B, 0.00100 M MgSO4, next-day (1a) column: printed "3.082"** on a µmho row
   whose 1-atm reading is 308.2 — almost certainly a misplaced decimal for 308.2.
3. Concentration spellings differ between tables: K2SO4 220.6×10⁻⁴ (Table III) vs
   .02207 (Appendices A, B); MgSO4 10.01×10⁻⁴/.001001 (Tables, App. A) vs 0.00100 M
   (App. B). Stored as printed per table.
4. Table IV prints no unit; equivalent-conductance units (ohm⁻¹ cm² equiv⁻¹) assumed in
   the unit column — flagged here because it is an inference, not a printed unit.
