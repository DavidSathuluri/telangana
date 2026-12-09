# Corrected heat–caste analysis snapshot

M10 run: `20261209_101344_565134`. All 96 eastern months verified, original overlap retained, corrected district coverage 100%. This is a computationally completed research snapshot, not a peer-reviewed release.

## Start here

- [Final figures and captions](manuscript_figures/02_corrected/FIGURE_CAPTIONS.md) — seven main, ten supplementary, one internal audit figure (18 PNG and 18 PDF).
- [Corrected daily temperatures](Data/processed_heat/district_daily_tmax_2001_2024.csv) and [district heat metrics](Data/processed_heat/district_heat_metrics_2001_2024.csv).
- [All HVI specifications](manuscript_audit/04_hvi_methodology/results/M05B_05_scores.csv). Model D (excluding moneylender and wet-land indicators) is the proposed main specification; Model A is the extended specification.
- [Updated statistical associations](manuscript_audit/05_statistical_robustness/results/M06_01_associations.csv) and [paired group gaps](manuscript_audit/05_statistical_robustness/results/M06_05_group_gaps.csv).
- [Climate correction audit](climate_correction/) and [source manifest](INPUT_SOURCE_MANIFEST.csv).

## Version and interpretation

The original repository files are retained as legacy results; use this snapshot for the corrected heat-only paper. The socioeconomic master is unchanged. Joint heat–PM2.5 outputs in the original repository were not recomputed by M10 and must not be labeled corrected. The source scripts were copied from the completed isolated run. The M10 pipeline source requires the original project layout and raw ERA5/IMD archives, which are not shipped here. This is an analysis-ready results archive, not a self-contained raw-data reproduction package. IMD raw files must be obtained from the official archive; derived NetCDF included: False.

## Limitations and source rights

The 0.001 K overlap tolerance is numerical, not a bias correction. IMD shows lower agreement for extreme heat frequency than daily variability; geographical exposure is modeled, not individual exposure. H2 is qualified, including adjusted p-values above 0.05. Spatial intervals are approximate; HVI is not validated against heat-health outcomes. GHMC reporting-boundary uncertainty remains. CEEW comparison is exploratory and weak. Review updated warnings, figure captions and journal data policies before submission. Verify source-specific redistribution terms for SEEEPC, geography, ERA5-Land, IMD-derived outputs and CEEW-derived scores before making this release public; the existing repository code license does not automatically license third-party data. No raw third-party archives or reference PDFs are included.
