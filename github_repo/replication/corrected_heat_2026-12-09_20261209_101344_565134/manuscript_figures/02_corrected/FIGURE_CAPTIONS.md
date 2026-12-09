# Manuscript figure guide — COVERAGE CORRECTED



Eastern ERA5-Land coverage corrected. Model D is the proposed conservative focus; Model A shown where appropriate. Final figure numbering and specification require author approval. Review regenerated results and visual exports before submission.



Main figures tell the substantive story; supplementary figures document uncertainty and reproducibility. Internal CEEW comparison is retained transparently, not presented as a comparable validation.



## Figure_1 — Geography of heat and social vulnerability

**Placement:** main

**What it demonstrates:** Separate climatic exposure, caste composition and the caste-blind composite; do not imply causal overlap.

**Draft caption:** 33 SEEEPC reporting units, GHMC outlined. (a) Mean annual number of March–June days when district-mean daily Tmax exceeds 40°C, 2001–2024. (b) Combined SC/ST population share. (c) Proposed conservative Model D (district total indicators; caste share not an input), min–max rescaled to 0–100. All maps use the same reporting geometry; not individual risk. North arrow indicates projected grid north.

**Files:** `main/Figure_1_geography.png` and `.pdf`

**Source inputs:** geometry; exposure; pop; scores



## Figure_2 — Caste concentration and district vulnerability

**Placement:** main

**What it demonstrates:** Compare descriptive association and spatial models; interpret updated coefficients.

**Draft caption:** (a) District scores and descriptive linear fit. (b) Regression slopes and model-based 95% intervals for A and D. Queen adjacency, row-standardized; spatial lag coefficient is not a total marginal effect. No causal inference. Each HVI independently scaled.

**Files:** `main/Figure_2_caste_concentration.png` and `.pdf`

**Source inputs:** scores; pop; assoc; reg



## Figure_3 — Caste-differentiated structural conditions

**Placement:** main

**What it demonstrates:** Occupation and housing show pronounced gaps; tap access is an important exception.

**Draft caption:** 33 paired reporting units, unweighted mean of caste-group minus OC reported percentages, reversed for protective indicators. Positive = hypothesized disadvantage; denominators differ by indicator (e.g., workforce versus households). Approximate 95% Gaussian spatial-HAC intervals, bandwidth 125 km, small-sample sensitivity only. Moneylender and wet-land indicators excluded here because denominators unresolved. No measured mediation or health effects.

**Files:** `main/Figure_3_structural_gaps.png` and `.pdf`

**Source inputs:** mechanisms; hac



## Figure_4 — Within-district caste vulnerability gaps

**Placement:** main

**What it demonstrates:** SC and ST gaps persist; BC estimates depend on the specification.

**Draft caption:** (a) Individual district-level paired differences for D; diamonds are equal-district means. Parentheses give positive districts out of 33. (b) Equal-district mean gaps and approximate 95% spatial-HAC intervals (125 km). All groups in a district share the same modeled exposure; it cancels in raw paired differences. A and D scores independently scaled; not measured personal exposure or health risk.

**Files:** `main/Figure_4_paired_caste_gaps.png` and `.pdf`

**Source inputs:** scores; gaps; hac



## Figure_5 — Climate-source and exposure sensitivity

**Placement:** main

**What it demonstrates:** Compare internal exposure sensitivity with alternative IMD climate source.

**Draft caption:** (a) District-level annual exceedance frequencies, coarse IMD footprint approximation versus ERA5-Land. (b) District rank correlations against the original >40°C ERA5 HVI; above separator: ERA5 metrics, below: IMD alternatives. (c) SC/ST share association using matched climate metrics; open symbols ERA5 and filled symbols IMD, colors identify A/D as in (b). The 38.25°C scenario is illustrative, not bias correction. IMD interpolated grid points are not true area means. No spatial inference in this figure.

**Files:** `main/Figure_5_climate_source_sensitivity.png` and `.pdf`

**Source inputs:** imd_exp; imd_sens; threshold_sens



## Figure_S1 — Index design and construction robustness

**Placement:** supplementary

**What it demonstrates:** Weights are explicit; rankings remain relatively stable under alternative construction.

**Draft caption:** Equal domain weighting for A/D; effective component weights shown, with disability as one composite. Asterisks denote unresolved denominators. Alternative models A–G compared with original score ranks. Distinct group and district normalizations.

**Files:** `supplementary/Figure_S1_index_design.png` and `.pdf`

**Source inputs:** weights; models



## Figure_S2 — Independent temperature benchmarking

**Placement:** supplementary

**What it demonstrates:** Compare daily agreement, site-dependent bias and threshold counts.

**Draft caption:** Ten matched IMD grid points, 29,280 paired daily temperatures (March–June 2001–2024). No bias correction. Spatially varying discrepancies and unresolved daily reporting convention limit interpretation. Benchmark is not ground truth or district-level validation.

**Files:** `supplementary/Figure_S2_imd_benchmark.png` and `.pdf`

**Source inputs:** pairs; sites; imd_thresholds; imd_metrics



## Figure_S3 — Spatial diagnostics and district influence

**Placement:** supplementary

**What it demonstrates:** Spatial regression reduces residual clustering; association direction is not driven by one unit.

**Draft caption:** Moran statistics use row-standardized Queen weights. Leave-one-out holds scores fixed, removes one unit from association calculation, and does not refit index or spatial regression. Diamond shows full-sample estimate.

**Files:** `supplementary/Figure_S3_spatial_diagnostics.png` and `.pdf`

**Source inputs:** moran; loo; assoc



## Figure_S4 — Weighting and spatial uncertainty

**Placement:** supplementary

**What it demonstrates:** SC/ST gaps survive the tested weighting and covariance choices.

**Draft caption:** Common weights apply total population to paired district gaps; group-specific population averages compare different geographic distributions. Not individual risk. Approximate spatial-HAC 95% intervals at three bandwidths; n=33, no exact or survey-design inference.

**Files:** `supplementary/Figure_S4_gap_robustness.png` and `.pdf`

**Source inputs:** weighted; hac



## Figure_S5 — Extended structural indicator contrasts

**Placement:** supplementary

**What it demonstrates:** Disclose the excluded indicators and the water-access exception.

**Draft caption:** Same definition as Figure 3, plus moneylender and wet-land indicators (asterisk: denominator uncertainty; do not interpret as all-household prevalence). Approximate spatial-HAC intervals, 125 km.

**Files:** `supplementary/Figure_S5_extended_mechanisms.png` and `.pdf`

**Source inputs:** mechanisms; hac



## Figure_S6 — Independent numerical reproduction

**Placement:** supplementary

**What it demonstrates:** Compare independently calculated corrected Model A scores.

**Draft caption:** M05 cross-check against a separate NumPy implementation of corrected Model A; original-vintage reproduction preserved in prior audit. District and pooled caste-specific indices evaluated separately; numerical reproducibility is not predictive validity.

**Files:** `supplementary/Figure_S6_reproduction.png` and `.pdf`

**Source inputs:** reproduction; repro_detail



## Figure_S7 — Alternative index geography

**Placement:** supplementary

**What it demonstrates:** Compare geographical pattern rather than absolute risk.

**Draft caption:** Identical SEEEPC geography, each HVI independently standardized and rescaled. GHMC outlined. Model D omits two indicators with denominator uncertainty.

**Files:** `supplementary/Figure_S7_alternative_hvi_maps.png` and `.pdf`

**Source inputs:** geometry; scores



## Figure_S8 — Geography of paired caste vulnerability gaps

**Placement:** supplementary

**What it demonstrates:** Show variation in paired caste-specific gaps across reporting units.

**Draft caption:** Within-district differences between pooled caste-specific Model D scores, shared symmetric color scale centered on zero. Positive values indicate higher modeled vulnerability than OC. GHMC outlined. Climate exposure cancels in the raw paired gap; not observed differences in personal exposure.

**Files:** `supplementary/Figure_S8_caste_gap_maps.png` and `.pdf`

**Source inputs:** geometry; scores



## Figure_I1 — Exploratory CEEW comparison

**Placement:** internal_audit

**What it demonstrates:** Report rank agreement; constructs and boundaries differ.

**Draft caption:** Conservative name-matched subset n=27; no exact geometry crosswalk. CEEW heat risk differs from caste-blind HVI in indicators, weights and periods. One source table page pending visual verification. Internal audit, not predictive validation; disclose if discussed.

**Files:** `internal_audit/Figure_I1_ceew_comparison.png` and `.pdf`

**Source inputs:** ceew

<!-- M09B EXPOSURE ADDENDUM -->

## Figure_6 — Geographical heat exposure and caste composition

**Placement:** main

**What it demonstrates:** Directly test whether caste concentration tracks heat alone, separately from composite HVI.

**Draft caption:** Each point is one of 33 SEEEPC reporting units. ERA5-Land district-mean daily Tmax >40°C, March–June 2001–2024. Dashed OLS lines are descriptive; Spearman ρ shown. Shares are compositional and not independent; log-ratio is an alternative contrast. Nominal p-values and BH correction across 54 exploratory associations are in source data; spatial dependence is assessed separately.

**Files:** `main/Figure_6_heat_vs_caste_share.png` and `.pdf`

**Source inputs:** population; era5; M09B_exposure_associations.csv

## Figure_7 — Caste-group geographical heat exposure

**Placement:** main

**What it demonstrates:** Compare where groups live without conflating exposure and adaptive capacity.

**Draft caption:** Group means weight district heat frequencies by independently verified 2024 group population counts. The dashed line is the all-population mean; SC+ST overlaps SC and ST and is not an additional exclusive category. Cumulative distributions assign each person the district-level exposure proxy; they are not individual observations or population histories. IMD is a coarse piecewise-constant footprint approximation. No inference from population size as independent sample size.

**Files:** `main/Figure_7_population_weighted_heat.png` and `.pdf`

**Source inputs:** counts; era5; imd; M09B_population_weighted_heat.csv

## Figure_S9 — Exposure–composition sensitivity

**Placement:** supplementary

**What it demonstrates:** Show whether direct geographical exposure associations depend on data source or heat definition.

**Draft caption:** 33 districts, nine heat metrics, six predictors; all 54 descriptive correlations shown. IMD and ERA5 use different spatial resolution. No claim of independence or causal association; the 38.25°C scenario is illustrative, not calibration.

**Files:** `supplementary/Figure_S9_heat_association_sensitivity.png` and `.pdf`

**Source inputs:** population; era5; imd; M09B_exposure_associations.csv

## Figure_S10 — Spatial robustness of direct heat association

**Placement:** supplementary

**What it demonstrates:** Distinguish descriptive concentration patterns from model-dependent spatial inference.

**Draft caption:** Outcome: mean annual district days >40°C; predictor: combined SC/ST share per 10 percentage points. OLS/HC3 and ML spatial lag/error coefficient intervals are nominal/model-based. Lag slope is not a total marginal impact. Queen adjacency reused from M06 (78 edges); Moran permutation tests are unadjusted. Failed spatial models, if any, are omitted and explicitly logged. Small n and differing spatial support limit inference.

**Files:** `supplementary/Figure_S10_heat_spatial_models.png` and `.pdf`

**Source inputs:** population; era5; imd; adjacency; M09B_heat_regression.csv; M09B_heat_moran.csv
