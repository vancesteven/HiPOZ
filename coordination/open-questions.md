# Open questions — hipozgenai

Anything ambiguous, destructive, or scientifically consequential goes here and
work **stops** until Steve resolves it. Include what you were doing, what the
options are, and your recommendation.

## 2026-09-15 — uncommitted working-tree changes excluded from PR #2

While propagating hipozgenai to main (PR #2), the working tree held changes
that have never been committed, so they are not in the PR:

- Modified: 20 `cortes2026/cortes_plots/*.pdf` (regenerated plots),
  `tests/test_gui_reorganization.py`, `.gitignore`
- Untracked: root-level planning notes (`PLOTTING_ARCHITECTURE.md`,
  `CLEANUP_EXECUTED.md`, etc.), `JesusCortes/`, `data/2025081[8-20]Cortes/`,
  `cortes2026/Cortes2026BenchtopData_pre20250624.csv`, mahboub2026 drafts
  (`main_revisions2.tex`, `supplement.tex`, `generate_correct_csv.py`, plus a
  `.py.save` backup and an `..._INCORRECT.csv`), several `tests/test_*.py`,
  `plot_all.sh`, `CLAUDE.md`, `AGENTS.md`, `plans/CODEX-QUEUE.md`,
  `coordination/inbox/`, this file
- Options: (a) commit the keepers (Aug 2025 Cortes data, new tests, agent-lane
  files) and delete the junk (`.py.save`, `_INCORRECT.csv`); (b) leave all
  as-is; (c) itemized review with Steve.
- Recommendation: (c) — the mix includes lab data and manuscript drafts, which
  are scientifically consequential and not mine to triage.

## 2026-09-15 — KCl reference value mismatch in tests/test_benchtop_data.py

`test_kcl_extraction` hard-codes an expected conductivity of 55.88 mS/cm for
20C, 0.5 M KCl ("from row 8, column 7"), but `JesusData2025.csv` currently
holds 57.83 mS/cm in that cell, so the test fails (tolerance 0.1). Either the
CSV was revised after the test was written or the test's expected value is
wrong. This is a scientific-data question, so neither the expected value nor
the tolerance was changed; the test is committed as-is and fails until
resolved. The companion NaCl:MgSO4 check (expected 69.09) passes.

Steve: which number is correct for 20C, 0.5 M KCl — 55.88 or 57.83?

## 2026-10-03 — what are the Sept 22-25 "Default" runs? (affects sigma(P,T) map)

The 171 raw sweeps uploaded to main in data/20260922-20260925 (all at 1-4 MPa,
~295-296 K, description "Default") were circuit-fitted with the usual CPE
model and converted with the curated dataset's shared K_cell = 128.40 1/m.
The resulting provisional sigma values step between flat plateaus (e.g. 9/22:
5.9 -> 6.6 -> 7.9 -> 8.6 S/m; 9/25 ends 7.5 -> 9.1 -> 11.7 -> 13.6), i.e.
these are NOT one fixed 52.168-ppt standard — they look like deliberate
composition/condition steps. Only ~9% of sweeps fall near nominal 8 S/m.

Steve: what was varied in these runs (dilutions? different standards? cell
work?), and which sweeps, if any, are the 8 S/m standard? Until then they are
excluded from quantitative pressure-trend fits; the plateaus near 8.3 S/m at
1-3 MPa vs the curated 8.11 S/m at 190 MPa (same T band) would imply only a
~ -2% change over 190 MPa if they are the undiluted standard with unchanged
K_cell.

## 2026-10-05 — regenerate Cortes McCleskey figures with fixed I + speciation?

Two model corrections landed on hipozgenai (see audit, 2026-10-05):
1. elecCondMcCleskey2012 now evaluates lambda_i at the TOTAL effective ionic
   strength, as MC12 specifies (was per-ion). KCl standards: errors improve
   from +2.3..+4.6% to within +-0.75%. This shifts EVERY McCleskey curve.
2. The Cortes pipeline (cortes_mccleskey.py, plot_cortes_with_mccleskey.py)
   now supports WATEQ4F speciation ('auto': on when Reaktoro is present).
   Benchtop validation shows MgSO4 RMS error is 78.6% WITHOUT speciation.

Both change figures intended for the Cortes et al. (2026) paper. Steve:
confirm before the paper figures are regenerated with the corrected model
(run on the Mac, where Reaktoro is installed, so 'auto' speciation engages).
Also: extend speciation.VERIFIED_COMPOUNDS to Na2SO4/Na2CO3 after
validate_speciation.py's MC12+spec column checks out there — the lambda
coefficients for NaSO4-/KSO4-/NaCO3- are now verified verbatim against the
published USGS table, so the old "provisional" doubt is retired.

## 2026-10-08 — two gaps left after the Cortes figure regeneration

1. **Mixtures are not speciated.** WATEQ4F speciation is only implemented for
   single salts (speciation.SALT_RECIPES). The NaCl:MgSO4 and Na2SO4:KCl
   mixture figures therefore get the ionic-strength fix but still assume full
   dissociation. For NaCl:MgSO4 this overestimates the model, because
   MgSO4(aq) association is large (only 26-59% of Mg stays free in pure
   MgSO4 over 0.02-1.7 m). Recommendation: generalize free_ion_molalities()
   to take an arbitrary {ion: molality} input with the union of elements
   (e.g. 'Na Mg Cl S O H'). It's a small change in Reaktoro, but it changes
   the mixture figures, so it needs your OK and has to be verified on the Mac.
2. **Four eis_plots weren't rebuilt and still show the pre-fix model:**
   mccleskey_comparison/MgSO4_vs_{concentration,temperature}_mccleskey.pdf,
   mixtures/Mixtures_vs_concentration.pdf, and
   single_salts/NaCl_vs_concentration.pdf. They come from the April
   0c435df run. The current plot_cortes_with_mccleskey.py run on the default
   dates (20250813-15Cortes) doesn't produce them, apparently because those
   dates have no MgSO4 single-salt EIS data. Copies are already in the
   archive. Options: (a) regenerate them using the dates that originally
   produced them, if you know which ones; (b) remove them from eis_plots/
   so nobody mistakes them for current results (git rm; the archive keeps a
   copy); (c) leave them. Recommendation: (b), unless they are paper figures.

## 2026-10-17 — remaining Cortes model-data misfits are data or validity-range issues (Steve to adjudicate)

After the corrections (cortes2026/prepost_comparison/prepost_summary.txt):
1. **Benchtop reads high.** Cortes 1.0 M KCl at 20 C (= 1.031 mol/kg, about
   the 1 D Demal standard) measures 10.61 S/m. Demal interpolated to 20 C
   gives about 10.19 S/m, so the meter reads +4%. That accounts for most of
   the residual NaCl misfit (-1..-7%, largest at low concentration). Was the
   benchtop meter's cell constant calibrated against a standard far from
   these conductivities? Recommendation: state it in the paper, or apply a
   KCl-referenced correction factor (your call; not done).
2. **Na2SO4 benchtop data are non-physical.** sigma at 5 C exceeds sigma at
   10 C at both 0.5 and 0.75 M. 0.75 M at 5/10 C and the 2:1 Na2SO4:KCl
   mixture (1.6 m Na2SO4) are supersaturated with respect to mirabilite.
   Recommend excluding them from the model comparison, or flagging them.
3. **High-concentration MgSO4 mixtures exceed the model's validity range.**
   NaCl:MgSO4 at 1.0-1.5 M is at an effective I of about 3-5 mol/kg, vs
   McCleskey (2012)'s validated I <= 0.7. The model overshoots there by
   13-43%. Recommend marking the validity limit on the figures.
4. Supersedes the 2026-10-08 item 1 (mixtures not speciated): now
   implemented; verify on the Mac.

## 2026-10-19 — Oct 2026 high-pressure uploads: which solution is which?
data/20261005-20261015 (merged from main) are all described 'Default'. Steve
says they include KCl and NaCl high-pressure runs. Needed per date: solute,
concentration, and which files are standards, before they can be curated.

## 2026-10-19 — Aug 2025 Cortes HP data adjudication
1. Aug 19 20 C descending sweep is about 9% below Aug 18/20 at matching P.
   Keep, flag, or exclude? **Steve 2026-11-07: near-room-T steps taken
   without T/P equilibration are left out of the clean sigma(P) plot.**
   cortes2026/plot_nacl_sigma_P.py lists the 12 excluded steps (EXCLUDED,
   with reasons). Still to confirm: the two ~20 C 600 MPa points (Aug 13
   16:05, Aug 19 16:35; both 4.47 S/m, kept) sit 5% below Aug 18 at 597 MPa.
   **Steve 2026-11-07: keep them.**
2. Aug 18 'Interesting Test' (3 files) and 'do not take first reading/value'
   (2 files) are in the curated set as ordinary measurements. Exclude?
3. Aug 19-20 use the Aug 18 cell constant (--cal-map). Aug 21 has standards
   (Jesus: data inaccurate except standards). Prefer an Aug 21 calibration?

## 2026-10-19 — Findings from labnotes/ (Jesus/Rose notebook, 2/5/26-8/29/26)
1. Temperature compensation: the notebook records discovering ~3/8/26 that
   probe temperature compensation had to be turned off in settings. The 2/5/26
   room-temperature (22.4-22.8 C) NaCl readings (0.5 M: 47.02/46.92/46.75;
   1 M: 86.47/86.33/86.28 mS/cm) match 25 C literature values (about 46.8 and
   85.8), i.e. they were compensated to 25 C. Benchtop rows taken before the
   fix may be compensated: candidate cause of the ~+4% meter offset and of
   the two NaCl 20 C replicate groups (4.37 vs 4.58 S/m at 0.5 M). The CSV
   has no measurement dates; which session is each row from?
2. Probe cell factor changed 0.485 (3/17) -> 0.477 (3/19), 1.7%.
3. Not in Cortes2026BenchtopData.csv: the 1.5 M NaCl + 0.0-1.0 M MgSO4
   series (probe at RT 2/26, 10 C 3/17, 5 C 3/19; 3 readings each), and the
   Gamry runs of the same series on 6/18-6/24/26 (page 7 gives a
   time->composition map that matches data/20260618,22,24 triplet-for-
   triplet; standards 84 uS, 2764 uS, 15 mS, 80 mS at 10:21-10:38 6/18).
   Curate them? Confirm '1:2' and '2:1' are 0.75:1.5 and 1.5:0.75 M.
4. Aug 2026 KCl high-pressure log: leak at 3:30 pm 8/19 (bolts tightened);
   Lauda chiller broke 8/20; automated 30->0->30 C cycles (1 h per 5 C step)
   from 8/27 at ~76 MPa, ~86 MPa 8/28 (dropped to ~72 MPa overnight, possible
   leak), ~96 MPa 8/29. Relevant to the KCl sigma(P,T) diagnosis.
5. Pages 9, 10 and 12 were not photographed (no IMG_0203); the notes do not
   cover Aug 2025 or Oct 2026.

## 2026-10-19 — Zachary Diaz's analysis (labnotes/*.xlsx, KCl PNG): what it settles and raises
Run identities (supersedes part of "Oct 2026 uploads: which solution is which?"
and the Sep 22-25 run-identity question):
- 20260917 / 20260923 / 20260924+25: 0.5 m NaCl (28.39 ppt), 1 bar,
  T cycles at bath setpoints -1, 5, 20, 25 C (Trials 1-3; 9/23 compares
  before/after a Gamry instrument recalibration). Standard: 8 S/m, Z = 14.95 /
  14.99 / 14.83 ohm (K ~ 119-120). Sep 21-22 are not covered.
- 20261009: 5 wt% NaCl (50.021 ppt, 0.901 m), 0 -> 200 -> 0 MPa at 22.8 C;
  reversible to <0.1%. No standard row; his sigma implies K = 100.2.
- 20261014-15: the KCl-standard sigma(P) plot (23.1-23.5 C, 0-200-0 MPa)
  matches these dates. Rises 8.0 -> 8.55 S/m; one 124 MPa triplet at 8.97
  is an outlier.
- 20261005-08: still unidentified (Oct 6: two 0-200-0 sweeps; Oct 7-8: slow
  sweep).
Questions:
1. Oct 9 cell constant: 5 wt% NaCl at 20 C is 7.01 S/m (CRC), and the Cortes
   benchtop NaCl interpolates to about 7.3; his 5.945 S/m at 22.8 C is ~20%
   low. With the September K (~119.6) it would be ~7.1. Which standard set
   K = 100.2, and did the cell change between September and October?
2. His T_K is the bath setpoint; the vessel thermometer read ~300 K
   throughout the 1-bar runs. Is the setpoint the right sample temperature?
3. Trial 1 at -1 C reads 31% below his reference (1.85 vs 2.70 S/m) and the
   following 5 C step stays low: partial freezing? Trial 2 ends with three
   readings at 2.5-2.6 S/m at 25 C (Z 45-48 ohm): exclude?
4. His 'Lit Value' column (2.699, 3.134, 4.431, 4.874 S/m at -1/5/20/25 C)
   is not McCleskey; his plotted McCleskey points match our pre-fix model
   (per-ion I bug). Source of the 'Lit' table?
5. Import his tables as zAnalysis configs for these folders?

### 2026-10-19 resolution (Steve)
- Q2 above: at 0 MPa the sample holder is immersed in the PolyCool chiller
  bath; T and P at 0 MPa are the bath values. Implemented: config rows with
  P_MPa = 0 (and header P <= 5 MPa) now override the Gamry header P/T in the
  headless and GUI paths (analysis_config.bath_state).
- Q5: imported (import_zanalysis_workbook.py). Oct 9 rows carry a note about
  the unresolved cell constant (Q1). Suspect rows (Trial 1 at -1 C, end of
  Trial 2) imported unexcluded, as Zachary left them.

### 2026-10-20 resolution (Steve)
- Excluded: the whole Oct 9 run (Q1 still open, so absolute sigma is unusable)
  and the three end-of-Trial-2 readings (Q3, second half). Applied by
  curate_diaz_2026.py; reasons in docs/DIAZ_2026_ANALYSIS.md.
- Trial 1 at -1 C and the low 5 C triplet after it stay included (Q3, first
  half, not decided).
- Still open: Q1 (Oct 9 K), Q4 ('Lit' source), Oct 5-8 identity. New: the
  trials disagree by up to ~11% at 20 C (Trials 1 and 3 below 'Lit', Trial 2
  above), and Trial 2 reads 0.9-3.6% higher after the Gamry recalibration
  against a pre-recalibration standard. Cause unknown; see the doc.

### 2026-11-05 — basis of the 52.168 ppt KCl standard (claude-code)
Steve: the 8 S/m (80 mS/cm) KCl standard is 52.168 ppt (also gamryTools.wKCl_ppt[80000]).
Against McCleskey (2012) at 25 C:
- g per kg **water** -> 0.6998 mol/kg -> MC12 7.998 S/m (label 8.000, -0.0%)
- g per kg **solution** (PlanetProfile Ppt2molal, used by gamryTools today) -> 0.7383 mol/kg -> 8.406 S/m (+5.1%)
The water basis matches the label; the solution basis does not. For the other bottles the basis barely matters (<1%).
Question: is 52.168 g/kg water? If so, standard molalities from wKCl_ppt are 5.5% high for the 80 mS bottle.
Interim: w_ppt = 52.168 written to the 20261014/15 and 20261105 configs; w_molal left blank.

### 2026-11-06 resolution (Steve)
Molal: 52.168 ppt is g KCl per kg water, 0.6998 mol/kg. Bottle: Environmental Express 00653-32.
Implemented: gamryTools.kcl_std_molal (all bottle labels now use it); tests/test_kcl_std_molality.py; w_molal = 0.699772 in the 20261014/15, 20261105, 20261106 configs.
(The supplier site refused automated fetches, so the basis rests on Steve's call plus the MC12 label match, not on the datasheet.)

## 2026-11-18 — Nov 16 NaCl and Nov 11–12 KCl
- Nov 16 K = 120.36 m⁻¹ from McCleskey (2011) at 1 bar. Is a post-repair KCl standard run planned to confirm it? (The Nov 5–12 KCl median is 120.62, within 0.2 %.)
- Nov 12 KCl 76 MPa (±12 Ω fits) and 52 MPa (13.30 Ω, off trend): exclude?
- 8 S/m bottle table vs MC12 differs by 2 % at 6 °C; which reference should set K for cold runs?

## 2026-11-20 — Nov 17–19 NaCl series and the post-repair KCl standard
- New runs: 5 wt% NaCl (0.902 m), 0–200–0 MPa isotherms at 24.8, 20.5, 16.2 (Nov 17–18), 11.5, 7.0 (Nov 18) and 2 °C (Nov 19), with a KCl 8 S/m standard at 1 bar on Nov 19 at 17:21 (24.3 °C).
- Cell constants:
  - Diaz's configs use K = 116.84 m⁻¹. Its source is not recorded; the hipoz results CSV gives K_cell 116.84 ± 0.66.
  - The Nov 19 standard against the bottle table gives K = 115.21 (MC12: 115.17).
  - Before the repair the Nov 5–12 standard gave K = 120.62.
  - So K changed about 4% across the repair, as expected if the soldered connection was redone.
- 1-bar check: with either K the NaCl readings fall below McCleskey (2011) by an amount that grows on cooling (Diaz K: −2.7% at 24.8 °C to −6.8% at 7.0 °C). The KCl standard showed no such trend before the repair (±0.5%, 6–25 °C).
  - Possible causes: thermal lag, or a series resistance in the repaired connection that matters more at high Z (cold, Z = 16–24 Ω vs 14.6 Ω for the standard).
  - A temperature-dependent cell constant is the least likely cause.
  - A KCl standard run at the cold temperatures would discriminate.
- Nov 19 17:50: three 1-bar sweeps at 285 K read 10.1–10.4 Ω, drifting. The cell was probably being reloaded or cooled; not used.
- Questions for Steve and Diaz: which K applies to Nov 17–19? Is a cold KCl standard run planned?

## 2026-11-23 — From Diaz notebook pp. 28–37 (cortes2026/diaz/LABNOTES.md)
- **Wire break (p. 31):** after "4:20 pm - swapped out KCl standard w/ 5 wt% NaCl", "wire broke - remade connection". Undated: Nov 12 or later. There was no KCl standard between Nov 12 and Nov 19. Ask Zach for the date and time.
- **Nov 19 external chiller (p. 35):** the 5 wt% NaCl "got it to work at 4:45 pm" after angling/tensioning the wires. The notebook gives "σ ≈ 1.5 S/m", which disagrees with the ~6 S/m expected; ask Zach what it refers to. "True Standard at 5:21 pm" is the KCl 8 S/m standard, so its K ≈ 115.2 is the one Zach accepts, if the solution T is the logged 24.3 °C. The 17:50 sweeps are 10 wt% NaCl, not bad KCl (labels corrected 2026-11-23).
- **Nov 17 4:52 pm (p. 33):** "1st 1 atm measurement is off due to not waiting long enough for temp. to settle. Wait 1 hour btw 5°C minimum". The 16.2 °C isotherm's anchor step (20261117_165100–165250) may therefore be unsettled. Proposed: anchor it on its closing 1-bar step instead. Steve to decide.
- **Nov 6 (p. 28):** "adjusted Chassis Ground before 100 MPa measurement", affecting sweeps from 20261106_133700 on. Check for a step change at 100 MPa.
- **10 wt% NaCl (Nov 20–23, pp. 36–37):** recorded in the notebook, but no data folders yet.

## 2026-11-24 — Turn the multi-start CPE fit on by default?
- `gamryTools` now has an opt-in multi-start fit (`--multistart`): the usual fixed-guess fit plus three starts with R0 from |Z| at the phase zero crossing; the lowest-residual fit wins if it beats the default by more than 1%. With it off (the default) every result is bit-identical to before.
- It removes the known jumps: all 102 Oct 14-15 and Nov 5 sweeps agree with the chained refit within 0.009%, including the Oct 14 124 MPa triplet (13.65 -> 14.55 ohm) and the five Nov 5 152-177 MPa sweeps (+2.2-2.4%), which are currently excluded as fit jumps.
- It also moves sweeps nobody flagged (per-sweep old/new R in cortes2026/diaz/multistart_refit.csv, 233 sweeps, 45 changed):
  - Sep 17: 095303-095450 and 103348-103441 by +4.3 to +5.2% (16.88 -> 17.75 ohm; the phase-zero |Z| is 24.1 ohm, so neither fit matches the model-free value); nine sweeps 111914-115136 by +0.46%; 165019/165112 by +0.88%.
  - Sep 23: six sweeps 170109-171320 by +0.26%. Sep 24: 122834 by +2.1%.
  - Oct 14 101-102 MPa (3) and Oct 15 (9) by +0.05-0.07%.
- Caveat: some winning fits are degenerate (e.g. CPE exponent ~1e-21 at Oct 14 125613; boundary R1 in the old fits). A lower residual with unphysical parameters is not evidence of a better R.
- Diaz's Z_Ohm tables came from the single-start fitter, so the supplement tables and sigma(P) figures would change if the default flips.
- Questions for Steve: (1) switch the default on? (2) add a physical-parameter screen (bounds on the CPE exponent and R1) first? (3) if on, re-include the Nov 5 152-177 MPa and Oct 14 124 MPa sweeps? (4) are the early Sep 17 sweeps (09:53-10:34) equilibration data that should be excluded regardless?

## 2026-11-30 — Nov 20–24 NaCl 1.9 mol/kg series: calibration decisions to confirm
**SIGNED OFF, Steve 2026-12-01** ("i sign off on the 1.9m calibration"): all three items below — the no-McCleskey-anchor decision, the flat 8.0 S/m bottle value, and the 2% standard-calibration uncertainty — are confirmed as the paper/poster treatment.
- The seven 10 wt% (1.900 mol/kg) isotherms (Nov 20–24, 1.0–29.6 °C, 0–200 MPa) are in the σ(P) pipeline with ONE K = 116.58 = 8.0 S/m × R(14.573) of the Nov 19 17:21 True Standard triplet — the same self-calibration the lab's zAnalysis configs embed (K = 116.56). Decisions taken, for sign-off:
  1. **No McCleskey anchor at 1.9 m.** MC11 tabulates only 0.5–1.0 mol/kg; MC12 is validated to I_eff = 0.7 and at 1.9 m implies K ≈ 132–137 (13–18% above the lab's, and inconsistent between 1 °C and 30 °C). The main figure's 1.9 m panel therefore carries the standard calibration (anchor_factor 1.0); the anchor-factors CSV records what MC12 would have implied, column `applied` = False.
  2. **Flat 8.0 S/m bottle value** for the standard, as the lab did. The standard was measured at 24.35 °C in the external chiller; a bottle-table T-correction would lower K by roughly 1–2%. Should it be applied?
  3. **ANCHOR_UNC = 2%** assumed for the standard calibration (bottle tolerance + external-chiller wire-orientation sensitivity + CPE fit). Assumption, not derived.
- **Figures need a TeX regeneration on macOS** — **resolved 2026-11-30**, Steve asked for an in-container install: TinyTeX (TeX Live 2026, aarch64) now lives in the container at ~/.TinyTeX with the preamble packages (stix, siunitx, upgreek/was, mhchem, dvipng, type1cm, cm-super), and the SeaFreeze dtype failure was traced to object-dtype arrays reaching scipy's splev — patched venv-locally in mlbspline/eval.py (cast to float64; sanity: water ρ(P)/ρ(1 bar) = 1.0409/1.0750 at 100/200 MPa, 25 °C). All six committed σ(P) figure files regenerated from the committed CSVs (no refitting) and committed (da2d0a5). The macOS run is no longer needed. Note the venv patch and TinyTeX live in the container only; a rebuilt container needs them again.
- **Poster hero (Fig B) swap?** — **answered by Steve 2026-11-30**: switch the focus to 1.9 m for the model comparison, but keep the current 0.9 m trend figure too. Implemented as a two-panel hero (left 0.9 m unchanged, right 1.9 m with Pan et al. evaluated at 1.900 mol/kg, the top of its fitted concentration range), file renamed fig_B_relative_sigma.{png,pdf}; TAKEAWAY text extended with the 1.9 m numbers.
- **Environment-dependent CPE fits (relates to the 2026-11-24 multi-start question):** refitting in the rebuilt container (scipy 1.18) sent two Nov 19 2 °C sweeps (124758 at 200 MPa, 141132 at 150 MPa) into a degenerate minimum (R +1.9%, R_unc 0.11 → 4.4/6.0 Ω), which would have moved that isotherm's rise from 11.2% to 10.5%. The committed healthy fits were restored by hand in the CSVs; any full pipeline rerun in this container will reintroduce them. A physical-parameter screen or the multi-start fit would fix this properly — fold into the 2026-11-24 decision.
- **Track the rev2 pptx in git?** Steve's PowerPoint edits to 2026AGU_Vance_Electrical_rev2.pptx were destroyed by a scripted rebuild on 2026-11-30 (guard now added; see audit). The pptx is untracked by convention, so there was no git recovery. Committing it (~11 MB per version) would make manual edits recoverable. Steve to decide; until then the .build-md5 guard is the only protection.

## 2026-11-30 — Consolidated 1-bar poster panels: two decisions to confirm
- **Garrity's Gamry triplets (Feb 19, 2026) are excluded from the consolidated 1-bar panels.** Her probe readings (0.5–2.0 mol/kg NaCl, treated as ≈25 °C because the probe's T-compensation was likely on) are included; the Gamry fits are not, because the cell constant is unresolved (K = 101.4 from the 15 mS standard vs 98.4 from the 2764 µS standard, a 3% gap flagged in cortes2026/garrity/README.md). Include them once the calibration is settled? **Steve 2026-12-01: ok to omit for now, but resolve ASAP.** **Resolution analysis done (2026-12-01, cortes2026/garrity/K_resolution.md): RECOMMEND K = 101.4 m⁻¹ (the 15 mS standard), residual ~1%.** **APPROVED, Steve 2026-12-01** — her Gamry NaCl series (sigma_Sm_K15mS) joins the consolidated 1-bar panels with the 2.0 mol/kg point flagged; findings to be written into the LaTeX project and fully documented in the figure scripts. Four convergent lines: the 2764 µS bottle's composition metadata is internally inconsistent (+6.7%); MC11 arbitration on her 0.5–1.0 mol/kg NaCl favors K15 (RMS 1.9% straddling zero vs 2.6% one-sided); her own probe readings imply K = 101.3 ± 0.6; and decisively, the same standards re-measured on June 18 give K15/K2764 = 0.996 — the Feb 19 3% gap is run-specific (plausibly ~0.7% carryover: the dilute standard was run 11 min after the 5.4× stronger one; June 18 ran dilute-first and shows no gap). Her 2.0 mol/kg point stays flagged (−3.6% off her own trend under ANY K; solution prep suspected). On sign-off, her Gamry NaCl series (sigma_Sm_K15mS) can join the consolidated 1-bar panels.
- **The literature scatter of the old MATLAB panels is dropped.** ARPS 1953, Defense Lab (Kraichman 1964), McCleskey 2011 experimental points and Tomsic et al. 2002 (MgSO4) exist in no data file in any repo here (only the Mahboub paper's PNGs, which are not reproducible). The new NaCl panel carries McCleskey et al. (2012) MODEL curves instead (solid to its 0.7 mol/kg validity, dashed beyond); the MgSO4 panel is data-only. If the literature points should return, they need transcription. **Steve 2026-12-01: yes — transcription request sent to ThermoLit (~/src/coordination/inbox/claude-thermolit.md): ARPS 1953 and Kraichman 1964 (NaCl), Tomsic et al. 2002 (MgSO4). McCleskey 2011 points need no transcription (the table is already in the σ(P) pipeline).**
- **Garrity's 5 and 10 °C mixture readings excluded from the mixtures panel** (added 2026-11-30, late): if her probe's temperature compensation was on (LABNOTES.md), those readings are ~25 °C-equivalents, not in-situ σ(T), and at ΔT ≈ 15–20 K the generic compensation coefficient is far off. Only her room-temperature readings are plotted (as ≈25 °C). Resolving the compensation question (probe settings or a re-measurement) would recover the cold mixture data.
  - **2026-12-01 — partially resolved, but NOTE A CONFLICT needing Steve's confirmation.** Steve: "temperature compensation was always turned off as far as I know." The notebook record (2026-10-19 findings, above at the 10-19 section) says compensation was discovered ON and turned off in settings ~2026-03-08, and the data agree quantitatively: the 2/5/26 NaCl readings at a written 22.4–22.8 °C match the 25 °C literature values (47.0/86.4 mS/cm at 0.5/1.0 M vs 46.8/85.8), where uncompensated readings would sit ~5% lower. Treatment applied = **date-based split**: 2/5 NaCl series and 2/26 RT mixtures stay ≈25 °C-equivalents; the 3/17 (10 °C) and 3/19 (5 °C) mixture series are post-fix, genuine in-situ, and are now INCLUDED in the mixtures panel. **RESOLVED, Steve 2026-12-01: "Trust the notebook."** The date-based split stands: Garrity Feb readings (2/5 NaCl, 2/26 RT mixtures) are ≈25 °C-equivalents (compensation on until the ~3/8 settings fix); her 3/17 and 3/19 cold mixture series are in-situ and included. Steve adds that **Leila Mahboub always had compensation off** — her full −10…25 °C benchtop set is genuine in-situ σ(T), as the consolidation assumes — and that the Garrity compensation issue was new to him.

## 2026-12-01 — MC12 deviation figure: findings and three decisions
- **"The data seem to differ from previous assessments" — Steve is right, and it is not a bug.** Opus-level trace (4+ points recomputed by hand end-to-end, all match the figure exactly): the change is the 2026-10-05 McCleskey implementation fix (cb9f0e0) — λ_i now evaluated at the solution's shared total ionic strength, as MC12 defines it, instead of per-ion I — plus WATEQ4F speciation for MgSO4. Effect: NaCl in-range deviations moved from ≈−1% to ≈+4–5% (RMS 2.6% → 6.6%); NaCl at −10 °C +17.3% → +22.5%; MgSO4 flipped sign, ≈−33% → ≈+29%. The deviation formula is identical everywhere: 100·(σ_meas − σ_MC12)/σ_MC12.
- **DECISION 1 — Mahboub paper text (mahboub2026/main_revisions2.tex) is inconsistent with its own Eq. (Δ).** Its headline figures "exceeding 150%" (MgSO4), "up to 3×", "up to 20%" (NaCl) match the PRE-fix model expressed as (model − meas)/meas (which reaches 179% and 21.6%), not the stated formula. Post-fix, the honest headline numbers are ≈+46% (MgSO4 0.33 m, 25 °C, speciated) and +22.5% (NaCl, −10 °C). Steve to decide how/whether to correct the paper text.
- **DECISION 2 — the green ±band on fig_1bar_mc12dev.** benchtop_1bar.py draws ±2% labeled "MC12's stated accuracy"; the Mahboub paper uses ±5% ("stated upper bounds"). Which is right? Figure currently shows ±2%.
- **DECISION 3 — x-axis.** The panels plot vs molality; per-salt validity shading would be exact if plotted vs I_eff instead. Presentation choice, Steve's call. (The validity convention itself is now identical in both panels: grey shade m > 0.7, dashed/open outside I_eff ≤ 0.7 & T ≥ 0 °C.)

## 2026-12-01 — Poster: Rev3 MC12/Urbanska block added in place — review requested
- Per Steve's request, 5 new shapes ("Rev3 ...") were added to 2026AGU_Vance_Electrical_rev2.pptx in the empty top-right rectangle (x 33.4–43.6, y 7.4–20.1 in), without touching any existing shape: heading, fig_1bar_mc12dev (cleaned: identical validity convention both panels, explicit formula in the y-label), an MC12-explanation text box, and the preliminary Urbanska ionic-surfaces figure + caption. Script: cortes2026/agu2026_poster/add_mc12_block.py (idempotent, lock-aware); geometry and payloads verified programmatically, visual check in PowerPoint pending — implemented, unverified (visual).
- The quoted cold-NaCl numbers (spline RMSE 2.0% vs MC12 13.2% below 5 °C) are from the conductivity-jpl report's MC12 Comparison table and are IN-SAMPLE for the spline model (the report itself says so). Credit line used: "Led by A. Urbanska (JPL, with S. Vance & J. Weber), in prep." Steve to confirm wording, numbers, and placement.

## 2026-12-01 — Horne & Fisher literature transcriptions: sign-off requested
- New in cortes2026/literature/ (all "checked by re-reading; not signed off"):
  - horne_johnson_1966_mgso4_conductivity.csv — 98 rows, Table I, ABSOLUTE k (S/cm), MgSO4 0.001/0.01/0.1 M, +14.2 → −2.28 °C. Independently cross-checked against conductivity-jpl's Horne1966 ingest: 86/98 digit-identical; the one disagreement is the published misprint we flag (and Urbanska silently corrected). Six published internal inconsistencies flagged in the CSV.
  - fisher_1962_{mgso4,k2so4,mgcl2,nacl,water_cell_constants}.csv — 293 rows completing Fisher (1962) beyond the KCl/water rows already in ThermoLit; Appendix-B raw chain reproduces Table III×ρ_r to ~0.3%. Two certain misprints flagged (6.6167→6.167 mmho; 3.082→308.2 µmho).
  - horne_courant_1964_kcl_{specific_conductance,activation_energy}.csv — DIGITIZED from Figs 1–2 (the Note has no tables): 0.100 M KCl, −1 to +9 °C, 1 atm; semi-quantitative (T ±0.05 °C, κ ±5e-6); 0 °C value matches Jones–Bradshaw 0.1-demal standard.
  - Horne & Young (1967) has NO tables (inventory + notes committed); its KCl K_P/K_1atm isotherm families (0.30/1.00 M bracketing our 0.70 mol/kg) are being digitized from Figs 4/5/11 — will also need digitization-grade sign-off.
  - Horne et al. (1968) water–alcohol paper: figures only, nothing aqueous tabulated; notes file only.
- Accepting figure-digitized literature as comparison curves (clearly labeled, evidence-class digitized, never calibration) is the assumption to confirm.

## 2026-12-02 — Sulfate figure ΔV° annotation: Fisher 1962 vs Fisher & Fox 1979 (DECISION)
cortes2026/nacl_sigma_P/sulfate_sigma_P_literature.* annotates MgSO4 ion-pair dissociation with
ΔV° = −7.3 ± 0.4 cm³/mol (Fisher 1962). The newly transcribed Fisher & Fox (1979, J. Solution
Chem. 8, 309–328; papers/fisher1979sulfate.pdf) revises MgSO4 at 25 °C to ΔV̄° = −9.0 cm³/mol
(−10.8 at 15 °C, −9.3 at 20 °C), from the same group with a FHFP (Fuoss–Hsia/Fernandez–Prini)
analysis, and reports the other divalent sulfates at −10.5…−12.0. The 1979 paper itself makes
the 1962 comparison on p. 321 (also citing Inada −7.7). Headline: Km rises ×~1.9 over 2000 atm
for all four sulfates (printed rows actually span 1.81–2.10; recorded in the NOTES).
DECISION needed (Steve): keep the 1962 value, switch the annotation to the 1979 value, or cite
both (e.g. "ΔV° = −7.3 (1962) → −9.0 (1979 re-analysis) cm³/mol")? Not changed pending sign-off.
Related: all Fisher & Fox 1979 transcriptions await the same literature sign-off as the
2026-12-01 batch (fisher_fox_1979_sulfate_*.csv, 14 flagged misprints/ambiguities in NOTES).
